// Bitwise prefill-split bisector for the real Ling 3.0 artifact.
//
// The serve layer restores a cache checkpoint at a text-stable boundary and
// prefills only the uncached suffix. Cache correctness therefore requires
// Prefill(a)+Prefill(b..end) to be bit-identical to one cold Prefill(end):
// not "close" (the forward test's tolerance gate covers formula errors) but
// bit-identical, because a restored turn continues generation from logits
// that the cached prefix was supposed to produce exactly. The existing
// parity tests never compare a bit-exact split against a cold run, so this
// tool is the measurement that localizes where (which cut shapes) the split
// stops being invariant.
//
// For every cut position it prints: the chunk decomposition of both paths
// (Executor::Prefill re-chunks any call at kPrefillChunkRows), the number of
// bitwise-different logits/hidden words, worst relative deviation, and
// whether the argmax survives. It asserts nothing; read the table.
//
// A spec is "cut" or "cut1:cut2[:...]" cumulative Prefill call boundaries.
// A spec "lb:<boundary>[:<bailes>]" switches to layer-localization mode: the
// trunk stops after each requested layer k (GUFO_LING3_BAIL_LAYER), both the
// cold chunk plan and a plan with an extra boundary at <boundary> run from
// scratch, and the pf_x_ chunk rows are compared over their overlapping
// absolute rows. The smallest bail k with a difference names the first layer
// whose fold depends on the chunk layout. "full" runs without a bail.
// Example: lb:2095:5,11,full
//
// Usage:
//   GUFO_LING3_FLASH_GGUF=/path/model.gguf prefill_split_bisect [total]
//   [spec...]
// Defaults: total=3119 (the cache-growth warm prompt), specs=1024 2048 2050
// 2909 2916 3052. Skips (77) without the GGUF.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "staging/models/ling3_0/kernels/rocm/executor.hpp"
#include "staging/models/ling3_0/weights.hpp"
#include "staging/tests/models/ling3_0/hip_test.hpp"

namespace l3 = gufo::models::ling3_0;
namespace rocm = l3::rocm;
namespace ht = gufo::tests::ling3_0;
namespace {

std::vector<float> DownloadRaw(const float* device, std::size_t count) {
  std::vector<float> values(count);
  ht::CheckHip(hipMemcpy(values.data(), device, count * sizeof(float),
                         hipMemcpyDeviceToHost),
               "download");
  return values;
}

std::uint32_t ArgMax(const std::vector<float>& v) {
  std::uint32_t best = 0;
  for (std::size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[best]) {
      best = static_cast<std::uint32_t>(i);
    }
  }
  return best;
}

// Deterministic pseudo-random token ids in [32, vocab_size): generic enough
// to exercise MoE routing and RoPE without depending on a tokenizer.
std::vector<std::int32_t> MakePrompt(std::uint32_t total, std::uint32_t vocab) {
  std::vector<std::int32_t> tokens(total);
  std::uint64_t state = 0x9E3779B97F4A7C15ULL;
  for (std::uint32_t i = 0; i < total; ++i) {
    state ^= state >> 12U;
    state ^= state << 25U;
    state ^= state >> 27U;
    const std::uint64_t value = state * 0x2545F4914F6CDD1DULL;
    tokens[i] = static_cast<std::int32_t>(32U + value % (vocab - 32U));
  }
  return tokens;
}

struct CompareStat {
  std::size_t differing{0};
  std::size_t first{0};
  double worst_rel{0.0};
  float a_first{0.0F};
  float b_first{0.0F};
};

CompareStat CompareWords(const std::vector<float>& a,
                         const std::vector<float>& b) {
  CompareStat stat;
  for (std::size_t i = 0; i < a.size(); ++i) {
    float xa = a[i];
    float xb = b[i];
    if (std::memcmp(&xa, &xb, sizeof(float)) != 0) {
      if (stat.differing == 0U) {
        stat.first = i;
        stat.a_first = xa;
        stat.b_first = xb;
      }
      ++stat.differing;
    }
    const double scale = 1.0 + std::fabs(static_cast<double>(xa));
    const double rel =
        std::fabs(static_cast<double>(xa) - static_cast<double>(xb)) / scale;
    if (rel > stat.worst_rel) {
      stat.worst_rel = rel;
    }
  }
  return stat;
}

// Rows [first, first+rows) of a [rows x stride] plane, packed.
std::vector<float> SliceRows(const std::vector<float>& plane,
                             std::uint32_t stride, std::size_t first,
                             std::size_t rows) {
  std::vector<float> out(static_cast<std::size_t>(rows) * stride);
  for (std::size_t r = 0; r < rows; ++r) {
    std::memcpy(out.data() + r * stride, plane.data() + (first + r) * stride,
                stride * sizeof(float));
  }
  return out;
}

void ReportRow(const std::string& tag, const std::string& cut,
               const std::vector<std::uint32_t>& chunks,
               const std::vector<float>& cold_logits,
               const std::vector<float>& cold_hidden,
               const std::vector<float>& logits,
               const std::vector<float>& hidden) {
  const CompareStat ls = CompareWords(cold_logits, logits);
  const CompareStat hs = CompareWords(cold_hidden, hidden);
  std::ostringstream cs;
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    cs << (i == 0 ? "" : "+") << chunks[i];
  }
  std::cout << tag << " cut=" << cut << " chunks=" << cs.str()
            << " logits_diff=" << ls.differing << "/" << cold_logits.size()
            << " hidden_diff=" << hs.differing << "/" << cold_hidden.size()
            << " worst_rel=" << ls.worst_rel << " argmax="
            << (ArgMax(cold_logits) == ArgMax(logits) ? "match" : "DIVERGE")
            << "\n";
  if (ls.differing != 0U) {
    std::cout << "    first logit diff @" << ls.first << ": cold=" << ls.a_first
              << " split=" << ls.b_first << "\n";
  }
  if (hs.differing != 0U) {
    std::cout << "    first hidden diff @" << hs.first
              << ": cold=" << hs.a_first << " split=" << hs.b_first << "\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  const char* path = std::getenv("GUFO_LING3_FLASH_GGUF");
  if (path == nullptr || path[0] == '\0') {
    std::cout << "SKIP: set GUFO_LING3_FLASH_GGUF\n";
    return 77;
  }
  constexpr std::uint32_t kChunk = rocm::Executor::kPrefillChunkRows;
  const auto decompose = [kChunk](std::uint32_t count) {
    std::vector<std::uint32_t> chunks;
    while (count != 0U) {
      const std::uint32_t step = count < kChunk ? count : kChunk;
      chunks.push_back(step);
      count -= step;
    }
    return chunks;
  };
  std::uint32_t total = 3119U;
  // A spec is "cut" or "cut1:cut2[:...]" cumulative Prefill call boundaries.
  std::vector<std::string> specs = {"1024", "2048", "2050",
                                    "2909", "2916", "3052"};
  if (argc > 1) {
    total = static_cast<std::uint32_t>(std::stoul(argv[1]));
    specs.clear();
    for (int i = 2; i < argc; ++i) {
      specs.emplace_back(argv[i]);
    }
  }

  std::string error;
  const auto stage = [](const char* what) {
    std::cout << "stage: " << what << "\n" << std::flush;
  };
  stage("open gguf");
  const auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  if (reader == nullptr) {
    std::cerr << "cannot open " << path << ": " << error << "\n";
    return 1;
  }
  stage("bind trunk");
  const auto weights = l3::ModelWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::cerr << "trunk bind failed: " << error << "\n";
    return 1;
  }
  std::optional<l3::MtpWeights> mtp;
  if (weights->config.nextn_layers > 0) {
    stage("bind mtp");
    auto bound = l3::MtpWeights::Bind(*reader, weights->config, &error);
    if (!bound.has_value()) {
      std::cerr << "MTP bind failed: " << error << "\n";
      return 1;
    }
    mtp = std::move(bound);
  }
  stage("upload device weights");
  const auto device = rocm::DeviceModel::Upload(
      *weights, *reader, mtp.has_value() ? &*mtp : nullptr, &error);
  if (device == nullptr) {
    std::cerr << "device upload failed: " << error << "\n";
    return 1;
  }
  const std::uint32_t scratch = ((total / kChunk) + 2U) * kChunk > 4096U
                                    ? ((total / kChunk) + 2U) * kChunk
                                    : 4096U;
  stage("create executor");
  const auto executor = rocm::Executor::Create(*device, scratch, &error);
  if (executor == nullptr) {
    std::cerr << "executor create failed: " << error << "\n";
    return 1;
  }
  stage("create session");
  const auto session = executor->CreateSession(total, &error);
  if (session == nullptr) {
    std::cerr << "session create failed: " << error << "\n";
    return 1;
  }

  const std::uint32_t vocab = weights->config.vocab_size;
  const std::uint32_t hid = weights->config.hidden_size;
  stage("build prompt");
  const std::vector<std::int32_t> prompt = MakePrompt(total, vocab);
  std::cout << "  vocab=" << vocab << " hidden=" << hid
            << " scratch=" << scratch
            << " layers=" << weights->config.num_layers << "\n";

  const auto run_split = [&](const std::vector<std::uint32_t>& parts) {
    session->Reset();
    ht::CheckHip(hipDeviceSynchronize(), "reset sync");
    std::size_t done = 0;
    for (const std::uint32_t part : parts) {
      if (!executor->Prefill(*session, prompt.data() + done, part, &error)) {
        std::cerr << "prefill part " << part << " failed: " << error << "\n";
        std::exit(1);
      }
      done += part;
    }
    ht::CheckHip(hipDeviceSynchronize(), "run sync");
    return std::make_pair(DownloadRaw(executor->logits(), vocab),
                          DownloadRaw(executor->h_out(), hid));
  };

  // Layer-localization: chunk-per-call plans (boundaries equal the executor's
  // own re-chunker, so each call runs exactly one chunk), trunk truncated
  // after `GUFO_LING3_BAIL_LAYER`, pf_x_ compared over absolute-row overlaps.
  const auto layer_bisect = [&](std::uint32_t boundary,
                                const std::vector<int>& bails) {
    const auto plan_from = [&](std::vector<std::uint32_t> parts) {
      std::vector<std::pair<std::uint32_t, std::uint32_t>> chunks;
      std::uint32_t abs = 0U;
      for (const std::uint32_t part : parts) {
        for (const std::uint32_t chunk : decompose(part)) {
          chunks.emplace_back(abs, chunk);
          abs += chunk;
        }
      }
      return chunks;
    };
    struct PlaneSnaps {
      std::vector<std::vector<float>> plane[3];
    };
    const auto run_plan = [&](const auto& chunks) {
      session->Reset();
      ht::CheckHip(hipDeviceSynchronize(), "lb reset");
      PlaneSnaps snaps;
      std::size_t done = 0;
      for (const auto& [abs, chunk] : chunks) {
        if (!executor->Prefill(*session, prompt.data() + done, chunk, &error)) {
          std::cerr << "lb prefill " << chunk << " failed: " << error << "\n";
          std::exit(1);
        }
        done += chunk;
        ht::CheckHip(hipDeviceSynchronize(), "lb chunk sync");
        const std::size_t words = static_cast<std::size_t>(chunk) * hid;
        snaps.plane[0].push_back(DownloadRaw(executor->pf_x(), words));
        snaps.plane[1].push_back(DownloadRaw(executor->pf_attn(), words));
        snaps.plane[2].push_back(DownloadRaw(executor->pf_ffn(), words));
      }
      return snaps;
    };
    const auto cold_chunks = plan_from(decompose(total));
    std::vector<std::uint32_t> split_parts = decompose(boundary);
    for (const std::uint32_t chunk : decompose(total - boundary)) {
      split_parts.push_back(chunk);
    }
    const auto split_chunks = plan_from(split_parts);
    const auto class_name = [&](int k) {
      const l3::Config& cfg = weights->config;
      std::string name =
          cfg.IsMlaLayer(static_cast<std::uint32_t>(k)) ? "mla" : "kda";
      name += cfg.IsDenseFfnLayer(static_cast<std::uint32_t>(k)) ? "/dense"
                                                                 : "/moe";
      return name;
    };
    for (const int bail : bails) {
      if (bail < 0) {
        unsetenv("GUFO_LING3_BAIL_LAYER");
      } else {
        setenv("GUFO_LING3_BAIL_LAYER", std::to_string(bail).c_str(), 1);
      }
      const auto cold = run_plan(cold_chunks);
      const auto split = run_plan(split_chunks);
      std::cout << "lb boundary=" << boundary << " bail="
                << (bail < 0 ? std::string("full") : std::to_string(bail))
                << (bail >= 0 ? " class=" + class_name(bail) : "") << "\n";
      bool any = false;
      static constexpr const char* kPlaneName[3] = {"x", "attn", "ffn"};
      for (int p = 0; p < 3; ++p) {
        for (std::size_t i = 0; i < split_chunks.size(); ++i) {
          const auto [s_abs, s_rows] = split_chunks[i];
          for (std::size_t j = 0; j < cold_chunks.size(); ++j) {
            const auto [c_abs, c_rows] = cold_chunks[j];
            const std::uint32_t lo = std::max(s_abs, c_abs);
            const std::uint32_t hi = std::min(s_abs + s_rows, c_abs + c_rows);
            if (lo >= hi) {
              continue;
            }
            const CompareStat st =
                CompareWords(SliceRows(cold.plane[p][j], hid, lo - c_abs,
                                       hi - lo),
                             SliceRows(split.plane[p][i], hid, lo - s_abs,
                                       hi - lo));
            if (st.differing == 0U) {
              continue;
            }
            any = true;
            std::cout << "    " << kPlaneName[p] << " split[" << s_abs << "+"
                      << s_rows << "] vs cold[" << c_abs << "+" << c_rows
                      << "] rows [" << lo << "," << hi
                      << ") diff=" << st.differing << "/" << (hi - lo) * hid
                      << " first_row=" << (st.first / hid + lo)
                      << " a=" << st.a_first << " b=" << st.b_first
                      << " worst_rel=" << st.worst_rel << "\n";
          }
        }
      }
      if (!any) {
        std::cout << "    EQ\n";
      }
      std::cout << std::flush;
    }
    unsetenv("GUFO_LING3_BAIL_LAYER");
  };

  // Stage-localization inside the first MLA layer: PrefillMla stops after
  // stage N (GUFO_LING3_BAIL_STAGE), the stage plane is compared over the
  // absolute-row overlaps of the odd chunk against the cold layout.
  const auto stage_bisect = [&](std::uint32_t boundary,
                                const std::vector<int>& stops) {
    const l3::Config& cfg = weights->config;
    std::uint32_t mla_layer = 0U;
    while (mla_layer < cfg.num_layers && !cfg.IsMlaLayer(mla_layer)) {
      ++mla_layer;
    }
    if (mla_layer >= cfg.num_layers) {
      std::cerr << "sb: model has no MLA layer\n";
      std::exit(1);
    }
    const std::uint32_t heads = cfg.num_heads;
    const auto stage_info = [](int stop) -> const char* {
      switch (stop) {
        case 1:
          return "q";
        case 2:
          return "qrp";
        case 3:
          return "pabs";
        case 4:
          return "qlatent";
        case 5:
          return "head";
        case 7:
          return "kv-cache";
        case 8:
          return "kpe-cache";
        case 9:
          return "mla-a";
        case 10:
          return "normed";
        default:
          return "attn";
      }
    };
    const auto stage_stride = [&](int stop) {
      switch (stop) {
        case 1:
          return static_cast<std::uint32_t>(heads) * cfg.mla_head_dim;
        case 2:
          return static_cast<std::uint32_t>(heads) * cfg.rotary_dim;
        case 3:
        case 4:
          return static_cast<std::uint32_t>(heads) * cfg.kv_lora_rank;
        case 5:
          return static_cast<std::uint32_t>(heads) * cfg.mla_value_dim;
        case 7:
          return cfg.kv_lora_rank;
        case 8:
          return cfg.rotary_dim;
        case 9:
          return cfg.kv_lora_rank + cfg.rotary_dim;
        default:
          return cfg.hidden_size;
      }
    };
    const auto stage_get = [&](int stop) -> const float* {
      switch (stop) {
        case 1:
          return executor->pf_mla_q();
        case 2:
          return executor->pf_mla_qrp();
        case 3:
          return executor->pf_mla_pabs();
        case 4:
          return executor->pf_mla_qlatent();
        case 5:
          return executor->pf_mla_head();
        case 7:
          return session->mla_kv(mla_layer);
        case 8:
          return session->mla_kpe(mla_layer);
        case 9:
          return executor->pf_mla_a();
        case 10:
          return executor->pf_normed();
        default:
          return executor->pf_attn();
      }
    };
    const auto plan_chunks = [&](std::vector<std::uint32_t> parts) {
      std::vector<std::pair<std::uint32_t, std::uint32_t>> chunks;
      std::uint32_t abs = 0U;
      for (const std::uint32_t part : parts) {
        for (const std::uint32_t chunk : decompose(part)) {
          chunks.emplace_back(abs, chunk);
          abs += chunk;
        }
      }
      return chunks;
    };
    const auto cold_chunks = plan_chunks(decompose(total));
    std::vector<std::uint32_t> split_parts = decompose(boundary);
    for (const std::uint32_t chunk : decompose(total - boundary)) {
      split_parts.push_back(chunk);
    }
    const auto split_chunks = plan_chunks(split_parts);
    setenv("GUFO_LING3_BAIL_LAYER", std::to_string(mla_layer).c_str(), 1);
    for (const int stop : stops) {
      const std::uint32_t stride = stage_stride(stop);
      setenv("GUFO_LING3_BAIL_STAGE", std::to_string(stop).c_str(), 1);
      // Cache planes are position-indexed from 0: each snapshot holds the
      // full written prefix [0, start + chunk), so the compare meta uses
      // absolute spans instead of chunk-local rows.
      const bool cache_plane = stop == 7 || stop == 8;
      const auto run_plane = [&](const auto& chunks) {
        session->Reset();
        ht::CheckHip(hipDeviceSynchronize(), "sb reset");
        std::vector<std::vector<float>> snaps;
        std::size_t done = 0;
        for (const auto& [abs, chunk] : chunks) {
          if (!executor->Prefill(*session, prompt.data() + done, chunk,
                                 &error)) {
            std::cerr << "sb prefill " << chunk << " failed: " << error << "\n";
            std::exit(1);
          }
          done += chunk;
          ht::CheckHip(hipDeviceSynchronize(), "sb chunk sync");
          const std::uint32_t rows =
              cache_plane ? abs + chunk : chunk;
          const float* plane = stage_get(stop);
          snaps.push_back(DownloadRaw(plane, static_cast<std::size_t>(rows) *
                                                stride));
        }
        return snaps;
      };
      const auto meta_of = [&](const auto& chunks) {
        std::vector<std::pair<std::uint32_t, std::uint32_t>> meta;
        for (const auto& [a, r] : chunks) {
          meta.emplace_back(cache_plane ? 0U : a,
                            cache_plane ? a + r : r);
        }
        return meta;
      };
      const auto cold_meta = meta_of(cold_chunks);
      const auto split_meta = meta_of(split_chunks);
      const auto cold = run_plane(cold_chunks);
      const auto split = run_plane(split_chunks);
      std::cout << "sb boundary=" << boundary << " layer=" << mla_layer
                << " stop=" << stop << " plane=" << stage_info(stop)
                << " stride=" << stride << "\n";
      bool any = false;
      for (std::size_t i = 0; i < split_chunks.size(); ++i) {
        const auto [s_abs, s_rows] = split_meta[i];
        for (std::size_t j = 0; j < cold_chunks.size(); ++j) {
          const auto [c_abs, c_rows] = cold_meta[j];
          const std::uint32_t lo = std::max(s_abs, c_abs);
          const std::uint32_t hi = std::min(s_abs + s_rows, c_abs + c_rows);
          if (lo >= hi) {
            continue;
          }
          const CompareStat st =
              CompareWords(SliceRows(cold[j], stride, lo - c_abs, hi - lo),
                           SliceRows(split[i], stride, lo - s_abs, hi - lo));
          if (st.differing == 0U) {
            continue;
          }
          any = true;
          std::cout << "    split[" << s_abs << "+" << s_rows << "] vs cold["
                    << c_abs << "+" << c_rows << "] rows [" << lo << "," << hi
                    << ") diff=" << st.differing << "/"
                    << static_cast<std::size_t>(hi - lo) * stride
                    << " first_row=" << (st.first / stride + lo)
                    << " a=" << st.a_first << " b=" << st.b_first
                    << " worst_rel=" << st.worst_rel << "\n";
        }
      }
      if (!any) {
        std::cout << "    EQ\n";
      }
      std::cout << std::flush;
    }
    unsetenv("GUFO_LING3_BAIL_LAYER");
    unsetenv("GUFO_LING3_BAIL_STAGE");
  };

  std::cout << "model=" << path << " total=" << total
            << " exec_chunk=" << kChunk << "\n"
            << std::flush;
  stage("cold run");
  const auto [cold_logits, cold_hidden] = run_split({total});
  ReportRow("cold   ", "0", decompose(total), cold_logits, cold_hidden,
            cold_logits, cold_hidden);

  for (const std::string& spec : specs) {
    if (spec.rfind("lb:", 0) == 0) {
      // lb:<boundary>[:<bail list>]  ("full" runs the complete trunk).
      const std::string rest = spec.substr(3);
      const std::size_t colon = rest.find(':');
      const std::uint32_t boundary = static_cast<std::uint32_t>(std::stoul(
          colon == std::string::npos ? rest : rest.substr(0, colon)));
      if (boundary == 0U || boundary >= total) {
        std::cerr << "bad lb boundary: " << spec << "\n";
        return 1;
      }
      std::vector<int> bails;
      std::istringstream bin(colon == std::string::npos
                                 ? "5,11,17,23,full"
                                 : rest.substr(colon + 1));
      std::string field;
      while (std::getline(bin, field, ',')) {
        bails.push_back(field == "full" ? -1 : std::stoi(field));
      }
      layer_bisect(boundary, bails);
      continue;
    }
    if (spec.rfind("sb:", 0) == 0) {
      // sb:<boundary>[:<stage list>]  (1..6 stage gates, 6 = full stage;
      // 7/8 compare the MLA kv/kpe cache prefix, 9/10 the mla_a/normed
      // planes with the full stage running).
      const std::string rest = spec.substr(3);
      const std::size_t colon = rest.find(':');
      const std::uint32_t boundary = static_cast<std::uint32_t>(std::stoul(
          colon == std::string::npos ? rest : rest.substr(0, colon)));
      if (boundary == 0U || boundary >= total) {
        std::cerr << "bad sb boundary: " << spec << "\n";
        return 1;
      }
      std::vector<int> stops;
      std::istringstream sin(colon == std::string::npos
                                 ? "1,2,3,4,5,6"
                                 : rest.substr(colon + 1));
      std::string field;
      while (std::getline(sin, field, ',')) {
        stops.push_back(std::stoi(field));
      }
      stage_bisect(boundary, stops);
      continue;
    }
    std::vector<std::uint32_t> bounds;
    std::istringstream in(spec);
    std::string field;
    bool ok = true;
    while (std::getline(in, field, ':')) {
      const std::uint32_t bound = static_cast<std::uint32_t>(std::stoul(field));
      if (bound == 0U || bound >= total ||
          (!bounds.empty() && bound <= bounds.back())) {
        ok = false;
        break;
      }
      bounds.push_back(bound);
    }
    if (!ok || bounds.empty()) {
      std::cerr << "bad spec: " << spec << "\n";
      return 1;
    }
    std::vector<std::uint32_t> parts;
    std::vector<std::uint32_t> chunks;
    std::uint32_t prev = 0U;
    for (const std::uint32_t bound : bounds) {
      parts.push_back(bound - prev);
      prev = bound;
    }
    parts.push_back(total - prev);
    for (const std::uint32_t part : parts) {
      for (const std::uint32_t chunk : decompose(part)) {
        chunks.push_back(chunk);
      }
    }
    const auto [logits, hidden] = run_split(parts);
    ReportRow("split  ", spec, chunks, cold_logits, cold_hidden, logits,
              hidden);
  }
  std::cout << "done\n";
  return 0;
}
