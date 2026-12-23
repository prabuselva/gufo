// Standalone prefill-GEMM microbenchmark for Gemma-4-26B-A4B dense
// projections: the production int8 path (`qfn_mmq_q8_0_dense`, FP32
// activations requantized to Q8_1 in-kernel) against the binary16 WMMA path
// (`gufo::core::hip::gemm::DenseF16Gemm`, Q8_0 weights dequantized to F16
// in LDS, F16 activations). Both consume the same block_q8_0 weight bytes.
//
// For each dense shape the trunk runs at pp2048 it reports the median kernel
// time of each path and the worst scale-relative error of each against a
// double-precision reference (dequantized weights x FP32 activations). This
// isolates the two levers franzmoca credits for its ~2x prefill lead: the F16
// matrix-core GEMM and its numerics. No model artifact is required.
//
// Weights are rotated across several buffers so the streamed working set
// exceeds the 32 MiB MALL cache; a single reused weight would look
// unrealistically fast. See docs/models/gemma4/OPTIMIZATION_DIFF.md.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "staging/core/gemm/dense_f16_gemm.hpp"
#include "qfn_mmq.h"  // gufo_qwen38_flash_next_mmq (staging/core/mmq)
#include "staging/tests/models/gemma4/hip_test.hpp"

namespace gemm = gufo::core::hip::gemm;
namespace t = gufo::tests::gemma4;

namespace {

// Synthetic block_q8_0 matrix (half scale + 32 int8 codes per 32-block), with
// the exactly dequantized rows returned for the double reference. Mirrors
// rocm_kernels_test.cpp MakeQ8.
struct Q8Matrix {
  std::vector<std::uint8_t> bytes;
  std::vector<float> values;
};

Q8Matrix MakeQ8(std::size_t rows, std::uint32_t cols, std::uint32_t seed,
                float scale_unit = 0.5F) {
  Q8Matrix out;
  const std::size_t nblocks = cols / 32;
  out.bytes.reserve(rows * nblocks * 34);
  out.values.resize(rows * cols);
  for (std::size_t idx = 0; idx < rows * nblocks; ++idx) {
    const float scale =
        scale_unit *
        static_cast<float>(static_cast<int>(t::NextRandom(&seed) & 0xFFFFU) -
                           32768) /
        32768.0F;
    const __half d = __float2half(scale);
    const auto* scale_bytes = reinterpret_cast<const std::uint8_t*>(&d);
    out.bytes.push_back(scale_bytes[0]);
    out.bytes.push_back(scale_bytes[1]);
    for (int i = 0; i < 32; ++i) {
      const std::int8_t code =
          static_cast<std::int8_t>(t::NextRandom(&seed) & 0xFFU);
      out.bytes.push_back(static_cast<std::uint8_t>(code));
      out.values[idx * 32 + static_cast<std::size_t>(i)] =
          __half2float(d) * code;
    }
  }
  return out;
}

// One dense projection shape: out[m][batch] = W[m][k] * x[batch][k].
struct Shape {
  const char* name;
  std::uint32_t m;  // output rows
  std::uint32_t k;  // reduction / input cols
};

// The dense projections the trunk runs per layer at pp2048 (hidden 2816,
// 16 heads, head_dim 256 SWA / 512 full, shared FFN 2112).
constexpr Shape kShapes[] = {
    {"q_proj_swa", 4096, 2816},   {"q_proj_full", 8192, 2816},
    {"attn_out_swa", 2816, 4096}, {"attn_out_full", 2816, 8192},
    {"ffn_gate_up", 2112, 2816},  {"ffn_down", 2816, 2112},
};

constexpr std::uint32_t kBatch = 2048;
constexpr int kWeightCopies = 4;  // rotate to exceed the 32 MiB MALL cache
constexpr int kWarmup = 3;
constexpr int kReps = 15;

// Mirrors HalfPlan in staging/models/gemma4/kernels/rocm/gemm.hip.cpp: the tile
// plan production selects for this model's widths, measured alongside auto.
gemm::DenseF16Plan HalfPlan(std::uint32_t m, std::uint32_t k) {
  if (m != 2816) {
    return gemm::DenseF16Plan::kAuto;
  }
  if (k >= 4096) {
    return gemm::DenseF16Plan::kStagedRowGroups8;
  }
  return k == 2112 ? gemm::DenseF16Plan::kRowGroups8
                   : gemm::DenseF16Plan::kAuto;
}

const char* PlanName(gemm::DenseF16Plan plan) {
  switch (plan) {
    case gemm::DenseF16Plan::kStagedRowGroups8:
      return "staged8";
    case gemm::DenseF16Plan::kRowGroups8:
      return "rgroups8";
    case gemm::DenseF16Plan::kAuto:
      break;
  }
  return "auto";
}

double Median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  if (n == 0) {
    return 0.0;
  }
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct Result {
  double int8_us = 0.0;
  double f16_us = 0.0;
  double f16_plan_us = 0.0;
  double int8_err = 0.0;
  double f16_err = 0.0;
  double f16_plan_err = 0.0;
  bool f16_supported = false;
  const char* plan = "auto";
};

Result BenchShape(const Shape& s) {
  Result r;
  const std::size_t wbytes = static_cast<std::size_t>(s.m) * (s.k / 32) * 34;

  // Rotating weight copies (distinct data) so the streamed set exceeds MALL.
  std::vector<std::unique_ptr<t::HipBuffer<std::uint8_t>>> weights;
  std::vector<Q8Matrix> host_w;
  weights.reserve(kWeightCopies);
  host_w.reserve(kWeightCopies);
  for (int c = 0; c < kWeightCopies; ++c) {
    host_w.push_back(MakeQ8(s.m, s.k, 0x1234ABCDU + c * 0x9E3779B1U));
    weights.push_back(std::make_unique<t::HipBuffer<std::uint8_t>>(wbytes));
    t::CheckHip(hipMemcpy(weights[c]->get(), host_w[c].bytes.data(), wbytes,
                          hipMemcpyHostToDevice),
                "upload weight");
  }

  // Activations: FP32 for the int8 path, its binary16 copy for the WMMA path.
  const std::size_t xcount = static_cast<std::size_t>(kBatch) * s.k;
  const std::vector<float> x = t::MakeValues(xcount, 0x6E6E6E6EU, 1.0F);
  std::vector<__half> xh(xcount);
  for (std::size_t i = 0; i < xcount; ++i) {
    xh[i] = __float2half(x[i]);
  }
  t::HipBuffer<float> d_x(xcount);
  t::Upload(&d_x, x);
  t::HipBuffer<__half> d_xh(xcount);
  t::CheckHip(
      hipMemcpy(d_xh.get(), xh.data(), d_xh.bytes(), hipMemcpyHostToDevice),
      "upload f16 activation");

  const std::size_t ocount = static_cast<std::size_t>(kBatch) * s.m;
  t::HipBuffer<float> d_out(ocount);

  hipEvent_t ev0, ev1;
  hipEventCreate(&ev0);
  hipEventCreate(&ev1);

  // --- int8 MMQ path (FP32 activations) ---
  for (int i = 0; i < kWarmup; ++i) {
    qfn_mmq_q8_0_dense(weights[i % kWeightCopies]->get(), d_x.get(),
                       d_out.get(), static_cast<int>(s.m),
                       static_cast<int>(kBatch), static_cast<int>(s.k),
                       nullptr);
  }
  std::vector<float> int8_times;
  for (int i = 0; i < kReps; ++i) {
    hipEventRecord(ev0);
    qfn_mmq_q8_0_dense(weights[i % kWeightCopies]->get(), d_x.get(),
                       d_out.get(), static_cast<int>(s.m),
                       static_cast<int>(kBatch), static_cast<int>(s.k),
                       nullptr);
    hipEventRecord(ev1);
    hipEventSynchronize(ev1);
    float ms = 0.0F;
    hipEventElapsedTime(&ms, ev0, ev1);
    int8_times.push_back(ms * 1000.0F);
  }
  r.int8_us = Median(int8_times);

  // --- binary16 WMMA path (F16 activations) ---
  const bool ok = gemm::DenseF16Gemm(weights[0]->get(), d_xh.get(), d_out.get(),
                                     kBatch, s.m, s.k, nullptr);
  r.f16_supported = ok;
  const auto time_plan = [&](gemm::DenseF16Plan plan) {
    for (int i = 0; i < kWarmup; ++i) {
      gemm::DenseF16Gemm(weights[i % kWeightCopies]->get(), d_xh.get(),
                         d_out.get(), kBatch, s.m, s.k, nullptr, plan);
    }
    std::vector<float> times;
    for (int i = 0; i < kReps; ++i) {
      hipEventRecord(ev0);
      gemm::DenseF16Gemm(weights[i % kWeightCopies]->get(), d_xh.get(),
                         d_out.get(), kBatch, s.m, s.k, nullptr, plan);
      hipEventRecord(ev1);
      hipEventSynchronize(ev1);
      float ms = 0.0F;
      hipEventElapsedTime(&ms, ev0, ev1);
      times.push_back(ms * 1000.0F);
    }
    return Median(times);
  };
  if (ok) {
    r.f16_us = time_plan(gemm::DenseF16Plan::kAuto);
    // The production plan for this shape and its timing next to the default.
    const gemm::DenseF16Plan plan = HalfPlan(s.m, s.k);
    r.plan = PlanName(plan);
    if (plan != gemm::DenseF16Plan::kAuto) {
      r.f16_plan_us = time_plan(plan);
    }
  }

  // --- correctness against a double reference on weight copy 0 ---
  // int8 path output.
  qfn_mmq_q8_0_dense(weights[0]->get(), d_x.get(), d_out.get(),
                     static_cast<int>(s.m), static_cast<int>(kBatch),
                     static_cast<int>(s.k), nullptr);
  t::CheckHip(hipDeviceSynchronize(), "int8 sync");
  const std::vector<float> int8_out = t::Download(&d_out, ocount);
  // binary16 path output.
  if (ok) {
    gemm::DenseF16Gemm(weights[0]->get(), d_xh.get(), d_out.get(), kBatch, s.m,
                       s.k, nullptr);
    t::CheckHip(hipDeviceSynchronize(), "f16 sync");
  }

  // Double reference (dequantized weights x FP32 activations). Sampled rows to
  // bound host cost: the reduction is O(batch*m*k) which is ~1e11 for the
  // largest shape, so check a strided subset of output entries.
  std::vector<float> ref;
  ref.reserve(ocount);
  const std::size_t stride = std::max<std::size_t>(1, ocount / 4096);
  std::vector<std::size_t> idxs;
  for (std::size_t i = 0; i < ocount; i += stride) {
    const std::size_t tok = i / s.m;
    const std::size_t row = i % s.m;
    double acc = 0.0;
    for (std::uint32_t j = 0; j < s.k; ++j) {
      acc += static_cast<double>(host_w[0].values[row * s.k + j]) *
             static_cast<double>(x[tok * s.k + j]);
    }
    ref.push_back(static_cast<float>(acc));
    idxs.push_back(i);
  }
  std::vector<float> int8_sub, f16_sub;
  int8_sub.reserve(idxs.size());
  f16_sub.reserve(idxs.size());
  for (const std::size_t i : idxs) {
    int8_sub.push_back(int8_out[i]);
  }
  if (ok) {
    const std::vector<float> f16_out = t::Download(&d_out, ocount);
    for (const std::size_t i : idxs) {
      f16_sub.push_back(f16_out[i]);
    }
    if (r.f16_plan_us > 0.0) {
      gemm::DenseF16Gemm(weights[0]->get(), d_xh.get(), d_out.get(), kBatch,
                         s.m, s.k, nullptr, HalfPlan(s.m, s.k));
      t::CheckHip(hipDeviceSynchronize(), "f16 plan sync");
      const std::vector<float> plan_out = t::Download(&d_out, ocount);
      std::vector<float> plan_sub;
      plan_sub.reserve(idxs.size());
      for (const std::size_t i : idxs) {
        plan_sub.push_back(plan_out[i]);
      }
      r.f16_plan_err = t::WorstRelativeToScale(ref, plan_sub);
    }
  }
  r.int8_err = t::WorstRelativeToScale(ref, int8_sub);
  if (ok) {
    r.f16_err = t::WorstRelativeToScale(ref, f16_sub);
  }

  hipEventDestroy(ev0);
  hipEventDestroy(ev1);
  return r;
}

}  // namespace

int main() {
  if (qfn_mmq_init(0) != 0) {
    std::fprintf(stderr, "qfn_mmq_init failed\n");
    return 1;
  }
  std::printf(
      "gemma4 dense prefill GEMM: int8 mmq vs binary16 WMMA "
      "(batch=%u, %d weight copies, median of %d reps)\n\n",
      kBatch, kWeightCopies, kReps);
  std::printf("%-14s %10s %10s %8s %10s %9s %8s %11s %11s\n", "shape",
              "int8_us", "f16_us", "speedup", "f16_plan", "plan", "plan_spd",
              "int8_err", "f16_err");
  for (const Shape& s : kShapes) {
    const Result r = BenchShape(s);
    if (!r.f16_supported) {
      std::printf("%-14s %10.1f %10s %8s %10s %9s %8s %12.3e %12s\n", s.name,
                  r.int8_us, "n/a", "n/a", "n/a", "n/a", "n/a", r.int8_err,
                  "unsupported");
      continue;
    }
    std::printf("%-14s %10.1f %10.1f %7.2fx", s.name, r.int8_us, r.f16_us,
                r.int8_us / r.f16_us);
    if (r.f16_plan_us > 0.0) {
      std::printf(" %10.1f %9s %7.2fx", r.f16_plan_us, r.plan,
                  r.f16_us / r.f16_plan_us);
    } else {
      std::printf(" %10s %9s %8s", "-", r.plan, "-");
    }
    std::printf(" %11.3e %11.3e", r.int8_err, r.f16_err);
    if (r.f16_plan_us > 0.0) {
      std::printf("  plan_err=%.3e", r.f16_plan_err);
    }
    std::printf("\n");
  }
  return 0;
}