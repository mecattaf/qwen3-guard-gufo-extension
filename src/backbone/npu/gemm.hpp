// Matrix products of the NPU backend (npu_backbone.hpp): y = W x for the
// backbone's four products per layer, behind one interface with two
// implementations, so both run the same host code:
//   device    (device_gemm.hpp) gufo's NPU programs through
//             <gufo/ext/experimental/npu.hpp>: Q8Gemm for Q8_0 weights,
//             BfpGemm for bfp16ebs8 weights. Written and compiled; never run
//             (no NPU on the build machine);
//   emulated  (emulated_gemm.hpp) the same operand formats on the CPU, packed
//             as gufo's host code packs them, with the device arithmetic
//             reproduced from the kernels' source. Used to judge the formats
//             against the CPU backend before an NPU exists.
//
// Formats (the weights are BF16 in the checkpoint):
//   q8x1   one Q8_0 plane: int8 codes, an f16-rounded scale per 32;
//   q8x2   two Q8_0 planes, codes then the residual's codes, as
//          lfm3-gufo-extension npu/dense.cpp uploads non-Q8_0 weights (K
//          doubled, x repeated per plane);
//   bfp16  bfp16ebs8: blocks of 8 values sharing an 8-bit exponent, int8
//          mantissas, as gufo's BfpGemm packs them.
// A backbone forward of at most kFewRows rows uses NpuFormats::few, a longer
// one NpuFormats::many (lfm3's split: Q8Gemm for decode-sized products,
// BfpGemm for prefills). The Stream session runs reply rows at most 16 per
// forward (pushes, classify and replay alike), so `many` serves only user
// turns of more than 16 tokens.
//
// Default: q8x2 for both. On the 60 Stream conversations, emulated on the
// CPU (qwen3_guard.npu_emulation, docs/QUALITY.md; emulated (format-level),
// not device), q8x2 everywhere is the only configuration that passes gate 4
// (probability diff 0.0015); q8x1 (0.061), bfp16 user turns with q8x2
// pushes (0.082, flags differ on 2 of 60 streams) and bfp16 everywhere
// (0.084) do not.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace gufo::models::qwen3_guard::backbone::npu {

enum class NpuFormat { kQ8x2, kQ8x1, kBfp16 };

[[nodiscard]] std::string_view FormatName(NpuFormat f);
[[nodiscard]] bool ParseFormat(std::string_view name, NpuFormat* out);

// Products of at most this many rows run in the `few` format (lfm3 npu
// backbone.cpp kQ8Rows; the Stream session's rows per forward).
inline constexpr int kFewRows = 16;

struct NpuFormats {
  NpuFormat few{NpuFormat::kQ8x2};
  NpuFormat many{NpuFormat::kQ8x2};
  [[nodiscard]] NpuFormat For(int rows) const {
    return rows <= kFewRows ? few : many;
  }
  [[nodiscard]] bool Uses(NpuFormat f) const { return few == f || many == f; }
  [[nodiscard]] std::string Name() const;  // "few=q8x2,many=q8x2"
};

class Gemm {
public:
  virtual ~Gemm() = default;
  // Uploads the n x k matrix `bf16` (row-major BF16 bit patterns, rows of
  // the stacked tensors) in `format`; returns its id for Run. Throws
  // std::runtime_error (or gufo::npu::Error) when it does not fit.
  virtual int Upload(NpuFormat format, int n, int k,
                     const std::uint16_t* bf16) = 0;
  // y [rows][n] = x [rows][k] times matrix `id` transposed.
  virtual void Run(int id, const float* x, int rows, float* y) = 0;
  // Bytes the uploaded matrices take where the products read them (the
  // device arenas, or host memory for the emulation).
  [[nodiscard]] virtual std::size_t WeightBytes() const = 0;
  [[nodiscard]] virtual std::string Describe() const = 0;
};

}  // namespace gufo::models::qwen3_guard::backbone::npu
