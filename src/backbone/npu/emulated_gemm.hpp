// The NPU products on the CPU: gufo's Q8Gemm and BfpGemm operand formats,
// packed as gufo's host code packs them, with the device arithmetic
// reproduced from the kernels' source (gufo 06aea4c2, read; see
// docs/DESIGN.md "NPU backend" for what is read and what is assumed).
//
// Q8 (src/platform/npu/q8_gemm.cpp, kernels/q8gemm/q8gemm.cc):
//   weights  Q8_0 codes and block scales (q8_quant.hpp); per K slice (Q8Gemm's
//            stream sets: a part of up to 32768 codes split into kp slices of
//            kc chunks of 512) and output, the largest block scale `top`;
//            each block scale becomes u = lround(scale / top * 32767), int16;
//   rows     per row and slice, int16 codes round-half-away of
//            x * 32767 / max|x|, the row scale max|x| / 32767;
//   device   per 32-code block the exact int32 dot of int8 codes and int16
//            row codes, times u, accumulated exactly in 64 bits; stored as
//            floor(acc / 2^24) and acc mod 2^32;
//   host     y += (float(hi) * 2^24 + float(lo & 0xFFFFFF)) * (row scale *
//            top / 32767) per slice in slice order, y starting at 0.
// BFP (src/platform/npu/bfp_gemm.cpp, host_ops.cpp, kernels/bfpgemm):
//   weights and rows  bfp16ebs8 blocks of 8 consecutive inputs, encoded by
//            gufo::npu::host::EncodeBfp16Blocks (the function BfpGemm's
//            packing calls), K padded to a multiple of 512 with zeros;
//   device   C starts at bf16 zero; per 64 inputs (one kernel call) the bf16 C
//            is loaded into an fp32 accumulator, the eight 8-value block dots
//            are added in k order (each exact: int8 mantissa products times
//            the two shared exponents), and C is stored back as bf16 rounded
//            to nearest even;
//   host     y = float(C).
// The integer parts are exact by construction; the order and rounding of the
// fp32 accumulation inside the BFP kernel are assumed (docs/DESIGN.md).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "src/backbone/backbone.hpp"
#include "src/backbone/npu/gemm.hpp"

namespace gufo::models::qwen3_guard::backbone {
class ThreadPool;
}

namespace gufo::models::qwen3_guard::backbone::npu {

class EmulatedGemm final : public Gemm {
public:
  // `threads` CPU workers split the outputs of a product.
  explicit EmulatedGemm(int threads);
  ~EmulatedGemm() override;

  int Upload(NpuFormat format, int n, int k,
             const std::uint16_t* bf16) override;
  void Run(int id, const float* x, int rows, float* y) override;
  [[nodiscard]] std::size_t WeightBytes() const override;
  [[nodiscard]] std::string Describe() const override;

  // Products run so far, per format (instrumentation for tests).
  [[nodiscard]] long long Products(NpuFormat format) const;

private:
  struct Q8;
  struct Bfp;
  struct Matrix;
  void RunQ8(const Q8& m, const float* x, int rows, float* y);
  void RunBfp(const Bfp& m, const float* x, int rows, float* y);
  std::unique_ptr<ThreadPool> pool_;
  std::vector<std::unique_ptr<Matrix>> matrices_;
  std::size_t bytes_{0};
  long long products_[3]{0, 0, 0};
};

// BackboneFactory of the npu backend on an EmulatedGemm (tests and tools;
// the providers never pick it): options.threads workers for the host
// operators and as many for the products.
[[nodiscard]] std::unique_ptr<Backbone> CreateEmulatedNpuBackbone(
    const std::string& dir, const BackboneOptions& options, std::string* err);

}  // namespace gufo::models::qwen3_guard::backbone::npu
