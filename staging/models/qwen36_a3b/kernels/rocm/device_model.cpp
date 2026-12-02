#include "staging/models/qwen36_a3b/kernels/rocm/device_model.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "src/runtime/hip/weight_upload.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"
#include "staging/models/qwen36_a3b/kernels/rocm/gemv.hpp"

namespace gufo::models::qwen36_a3b::rocm {
namespace {

/// Requantizes one Q6_K row (`cols` elements, `cols % 256 == 0`) to Q8_0 at
/// `q8` (`cols / 32` blocks of 34 bytes). The Q6_K row is dequantized to float
/// through the canonical oracle routine, then each 32-element group is encoded
/// as {half d; int8 qs[32]} with d = amax / 127 rounded to half and qs the
/// nearest integer of v / d. Q8_0 is finer than Q6_K, so the requant error is
/// below the source quant's own step; `scratch` holds `cols` floats.
void RequantQ6KRowToQ8_0(const void* q6, std::uint8_t* q8, std::size_t cols,
                         float* scratch) {
  gufo::quant::DequantizeQ6_K(q6, scratch, cols);
  const std::size_t nblocks = cols / 32;
  for (std::size_t b = 0; b < nblocks; ++b) {
    const float* v = scratch + b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float a = std::fabs(v[i]);
      if (a > amax) {
        amax = a;
      }
    }
    const __half dh = __float2half_rn(amax * (1.0f / 127.0f));
    const float d = __half2float(dh);
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    gufo::quant::block_q8_0 blk;
    std::memcpy(&blk.d, &dh, sizeof(blk.d));
    for (int i = 0; i < 32; ++i) {
      long q = std::lrintf(v[i] * id);
      if (q > 127) {
        q = 127;
      } else if (q < -127) {
        q = -127;
      }
      blk.qs[i] = static_cast<std::int8_t>(q);
    }
    std::memcpy(q8 + b * sizeof(gufo::quant::block_q8_0), &blk, sizeof(blk));
  }
}

/// Streams one tensor's payload from disk into a fresh device allocation. The
/// GEMV tier reads exactly `row_bytes` per row, so no tail margin is needed.
struct Uploader {
  hip::WeightUpload& stager;
  std::vector<void*>& allocations;
  std::size_t& bytes;
  std::string* error;
  bool ok{true};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  // Dense projections uploaded as BF16 are retyped to binary16 and converted
  // in place after the staged uploads finish. F16 gives the dense tier a
  // native tensor-core route (no BF16 staging/conversion per call), and any
  // weight magnitude outside the binary16 range fails the load rather than
  // saturating silently. The routed experts stay on the WMMA tier, which
  // reads BF16 natively. The F32 router and shared-expert gate projections
  // are retyped by ConvertRouterHalves (out of place, after the flush).
  struct HalfJob {
    void* data;
    std::size_t count;
    std::string name;
  };
  std::vector<HalfJob> halves;

  void Half(DeviceTensor& d, const std::string& name) {
    if (!ok || d.empty() || d.type != core::GgmlType::kBF16) {
      return;
    }
    halves.push_back(
        {d.data, static_cast<std::size_t>(d.rows) * d.cols * d.experts, name});
    d.type = core::GgmlType::kF16;
  }

  // Runs the queued in-place BF16 -> binary16 conversions. Must be called
  // after the staging pipeline has flushed, so every source buffer holds its
  // final bytes.
  bool ConvertHalves() {
    if (halves.empty() || !ok) {
      return ok;
    }
    std::vector<std::uint32_t*> counters(halves.size(), nullptr);
    for (std::size_t i = 0; i < halves.size(); ++i) {
      if (hipMalloc(&counters[i], sizeof(std::uint32_t)) != hipSuccess ||
          hipMemset(counters[i], 0, sizeof(std::uint32_t)) != hipSuccess) {
        Fail("hipMalloc failed for BF16 conversion check of " + halves[i].name);
        break;
      }
      ConvertBf16ToHalf(halves[i].data, halves[i].count, counters[i], nullptr);
    }
    if (ok && hipDeviceSynchronize() != hipSuccess) {
      Fail("device sync failed during BF16 -> binary16 conversion");
    }
    for (std::size_t i = 0; ok && i < halves.size(); ++i) {
      std::uint32_t overflow = 0;
      if (counters[i] != nullptr) {
        if (hipMemcpy(&overflow, counters[i], sizeof(overflow),
                      hipMemcpyDeviceToHost) != hipSuccess) {
          Fail("readback failed for BF16 conversion check of " +
               halves[i].name);
          break;
        }
      }
      if (overflow > 0) {
        Fail("tensor " + halves[i].name + " has " + std::to_string(overflow) +
             " BF16 values outside the binary16 range");
      }
    }
    for (std::uint32_t* c : counters) {
      if (c != nullptr) {
        (void)hipFree(c);
      }
    }
    return ok;
  }

  // Retypes the resident F32 router and shared-expert gate projections to
  // binary16 after the staged uploads finish (called once the layers are
  // final, so the DeviceTensor addresses are stable). The 4-byte source
  // shrinks to 2 bytes, so each retype converts out of place, swaps the
  // tensor over and frees the original buffer. F32 SGEMM on these skinny
  // row-major shapes is the prefill/decode router cost the F16 route
  // halves; any weight magnitude outside the binary16 range fails the load.
  bool ConvertRouterHalves(std::vector<DeviceLayer>& layers, DeviceLayer* mtp) {
    struct Job {
      DeviceTensor* tensor;
      void* src;
      std::size_t src_size;
      void* dst;
      std::uint32_t* counter;
      std::string name;
    };
    std::vector<Job> jobs;
    auto want = [&](DeviceTensor& t, const std::string& name) {
      if (t.empty() || t.type != core::GgmlType::kF32 || !ok) {
        return;
      }
      Job job{
          &t,
          t.data,
          static_cast<std::size_t>(t.rows) * t.cols * t.experts * sizeof(float),
          nullptr,
          nullptr,
          name};
      const std::size_t count =
          static_cast<std::size_t>(t.rows) * t.cols * t.experts;
      if (hipMalloc(&job.dst, count * sizeof(__half)) != hipSuccess) {
        Fail("hipMalloc failed for F32 retype of " + name);
        return;
      }
      allocations.push_back(job.dst);
      bytes += count * sizeof(__half);
      if (hipMalloc(&job.counter, sizeof(std::uint32_t)) != hipSuccess ||
          hipMemset(job.counter, 0, sizeof(std::uint32_t)) != hipSuccess) {
        Fail("hipMalloc failed for F32 conversion check of " + name);
        (void)hipFree(job.dst);
        allocations.erase(
            std::find(allocations.begin(), allocations.end(), job.dst));
        return;
      }
      ConvertF32ToHalf(static_cast<const float*>(t.data),
                       static_cast<__half*>(job.dst), count, job.counter,
                       nullptr);
      jobs.push_back(job);
    };
    for (std::size_t i = 0; i < layers.size() && ok; ++i) {
      want(layers[i].router, "layer " + std::to_string(i) + " router");
      want(layers[i].shexp_gate_inp,
           "layer " + std::to_string(i) + " shexp_gate_inp");
    }
    if (mtp != nullptr && ok) {
      want(mtp->router, "mtp router");
      want(mtp->shexp_gate_inp, "mtp shexp_gate_inp");
    }
    if (ok && hipDeviceSynchronize() != hipSuccess) {
      Fail("device sync failed during F32 -> binary16 router retype");
    }
    for (Job& job : jobs) {
      std::uint32_t overflow = 0;
      if (hipMemcpy(&overflow, job.counter, sizeof(overflow),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        Fail("readback failed for F32 conversion check of " + job.name);
        break;
      }
      if (overflow > 0) {
        Fail("tensor " + job.name + " has " + std::to_string(overflow) +
             " F32 values outside the binary16 range");
        break;
      }
      DeviceTensor* t = job.tensor;
      bytes -= job.src_size;
      auto slot = std::find(allocations.begin(), allocations.end(), job.src);
      if (slot != allocations.end()) {
        allocations.erase(slot);
      }
      t->data = job.dst;
      t->type = core::GgmlType::kF16;
      t->row_bytes = static_cast<std::size_t>(t->cols) * sizeof(__half);
      (void)hipFree(job.src);
    }
    for (Job& job : jobs) {
      (void)hipFree(job.counter);
    }
    return ok;
  }

  DeviceTensor Copy(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok) {
      return d;
    }
    if (t.type == core::GgmlType::kQ6_K) {
      return CopyQ6Upcast(t);
    }
    const std::size_t size = t.SizeBytes();
    void* ptr = nullptr;
    if (hipMalloc(&ptr, size) != hipSuccess) {
      Fail("hipMalloc failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes)");
      return d;
    }
    allocations.push_back(ptr);
    bytes += size;
    if (!stager.Copy(t.shard, t.file_offset, size, ptr, error)) {
      Fail("upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return d;
    }
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    d.row_bytes = t.RowBytes();
    return d;
  }

  // The GEMV and WMMA tiers decode Q8_0 but not Q6_K, so the few Q6_K expert
  // tensors this artifact stores are requantized to Q8_0 on the host during
  // upload (see RequantQ6KRowToQ8_0). The rows are read straight from the
  // mapped file and copied up in one transfer; the resident tensor is then a
  // plain Q8_0 stack the rest of the pipeline already handles.
  DeviceTensor CopyQ6Upcast(const TensorRef& t) {
    DeviceTensor d;
    const std::size_t cols = static_cast<std::size_t>(t.cols);
    const std::size_t rows = static_cast<std::size_t>(t.rows);
    const std::size_t experts = static_cast<std::size_t>(t.experts);
    const std::size_t q6_row = t.RowBytes();
    const std::size_t q8_row = (cols / 32) * sizeof(gufo::quant::block_q8_0);
    const std::size_t total = q8_row * rows * experts;
    std::vector<std::uint8_t> host(total);
    std::vector<float> scratch(cols);
    for (std::size_t e = 0; e < experts; ++e) {
      const std::uint8_t* src = t.Expert(e);
      for (std::size_t r = 0; r < rows; ++r) {
        RequantQ6KRowToQ8_0(src + q6_row * r,
                            host.data() + q8_row * (e * rows + r), cols,
                            scratch.data());
      }
    }
    void* ptr = nullptr;
    if (hipMalloc(&ptr, total) != hipSuccess) {
      Fail("hipMalloc failed for " + std::string(t.name) + " (" +
           std::to_string(total) + " bytes)");
      return d;
    }
    allocations.push_back(ptr);
    bytes += total;
    if (hipMemcpy(ptr, host.data(), total, hipMemcpyHostToDevice) !=
        hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    d.data = ptr;
    d.type = core::GgmlType::kQ8_0;
    d.cols = static_cast<std::uint32_t>(cols);
    d.rows = static_cast<std::uint32_t>(rows);
    d.experts = static_cast<std::uint32_t>(experts);
    d.row_bytes = q8_row;
    return d;
  }

  DeviceLayer Layer(const LayerWeights& l) {
    DeviceLayer d;
    d.linear = l.linear;
    d.attn_norm = Copy(l.attn_norm);
    d.post_attention_norm = Copy(l.post_attention_norm);
    if (l.linear) {
      d.ssm_qkv = Copy(l.ssm_qkv);
      d.ssm_gate = Copy(l.ssm_gate);
      d.ssm_conv1d = Copy(l.ssm_conv1d);
      d.ssm_alpha = Copy(l.ssm_alpha);
      d.ssm_beta = Copy(l.ssm_beta);
      d.ssm_dt = Copy(l.ssm_dt);
      d.ssm_a = Copy(l.ssm_a);
      d.ssm_norm = Copy(l.ssm_norm);
      d.ssm_out = Copy(l.ssm_out);
    } else {
      d.attn_q = Copy(l.attn_q);
      Half(d.attn_q, "attn_q");
      d.attn_k = Copy(l.attn_k);
      Half(d.attn_k, "attn_k");
      d.attn_v = Copy(l.attn_v);
      Half(d.attn_v, "attn_v");
      d.attn_out = Copy(l.attn_out);
      Half(d.attn_out, "attn_out");
      d.attn_q_norm = Copy(l.attn_q_norm);
      d.attn_k_norm = Copy(l.attn_k_norm);
    }
    d.router = Copy(l.router);
    d.ffn_gate_exps = Copy(l.ffn_gate_exps);
    d.ffn_up_exps = Copy(l.ffn_up_exps);
    d.ffn_down_exps = Copy(l.ffn_down_exps);
    d.shexp_gate_inp = Copy(l.shexp_gate_inp);
    d.shexp_gate = Copy(l.shexp_gate);
    Half(d.shexp_gate, "shexp_gate");
    d.shexp_up = Copy(l.shexp_up);
    Half(d.shexp_up, "shexp_up");
    d.shexp_down = Copy(l.shexp_down);
    Half(d.shexp_down, "shexp_down");
    d.nextn_enorm = Copy(l.nextn_enorm);
    d.nextn_hnorm = Copy(l.nextn_hnorm);
    d.nextn_eh_proj = Copy(l.nextn_eh_proj);
    d.nextn_shared_head_norm = Copy(l.nextn_shared_head_norm);
    return d;
  }
};

}  // namespace

DeviceModel::~DeviceModel() {
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(const ModelWeights& w,
                                                 const core::GgufReader& reader,
                                                 const MtpWeights* mtp,
                                                 std::string* error_msg) {
  std::unique_ptr<DeviceModel> m(new DeviceModel());
  m->config_ = w.config;
  const auto regions = reader.GetMappedRegions();
  std::vector<core::GgufMappedRegion> shards(regions.begin(), regions.end());
  auto stager = hip::WeightUpload::Create(shards, error_msg);
  if (!stager) {
    return nullptr;
  }
  Uploader up{*stager, m->allocations_, m->bytes_, error_msg};
  m->token_embd_ = up.Copy(w.token_embd);
  m->output_ =
      w.output.data == w.token_embd.data ? m->token_embd_ : up.Copy(w.output);
  m->output_norm_ = up.Copy(w.output_norm);
  m->layers_.reserve(w.layers.size());
  for (const auto& l : w.layers) {
    m->layers_.push_back(up.Layer(l));
    if (!up.ok) {
      return nullptr;
    }
  }
  if (mtp != nullptr) {
    m->mtp_ = up.Layer(mtp->block);
    m->has_mtp_ = true;
  }
  if (!up.ok || !stager->Finish(error_msg) || !up.ConvertHalves() ||
      !up.ConvertRouterHalves(m->layers_, m->has_mtp_ ? &m->mtp_ : nullptr)) {
    return nullptr;
  }
  return m;
}

}  // namespace gufo::models::qwen36_a3b::rocm