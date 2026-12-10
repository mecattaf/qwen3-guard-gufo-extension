// BF16 weights as Q8_0 planes for gufo::npu::Q8Gemm, and the row layout the
// products take. Shared by the device Gemm and its CPU emulation, so both
// see the same codes and scales.
//
// Adapted from lfm3-gufo-extension npu/dense.cpp at cd7b8514 (v0.7.0, MIT,
// Copyright (c) 2026 gufo contributors): Quantize32 (codes and the
// f16-rounded scale of 32 values), the two-plane upload (codes, then the
// codes of the residual, K doubled) and Run's row layout (columns padded to
// a multiple of 32 and repeated per plane). Changed: the rows come from BF16
// tensors, the planes are a parameter (one plane is the same Quantize32
// without the residual), and the packing returns arrays instead of uploading.
#pragma once

#include <cstdint>
#include <vector>

namespace gufo::models::qwen3_guard::backbone::npu {

struct Q8Planes {
  int n{0};       // output rows
  int k{0};       // input columns
  int kp{0};      // k rounded up to a multiple of 32
  int planes{1};  // 1 or 2
  // [n][kp * planes] codes and [n][kp * planes / 32] block scales, plane 2
  // (the residual) after plane 1 within each row.
  std::vector<std::int8_t> codes;
  std::vector<float> scales;
  [[nodiscard]] int Width() const { return kp * planes; }
};

// Q8_0 of 32 values: writes the codes and returns the f16-rounded scale
// (lfm3 dense.cpp Quantize32).
float Quantize32(const float* v, std::int8_t* codes);

// Quantizes the n x k BF16 matrix (row-major bit patterns) to `planes` Q8_0
// planes. Rows are independent; `threads` > 1 splits them.
Q8Planes QuantizeQ8(const std::uint16_t* bf16, int n, int k, int planes,
                    int threads = 1);

// The rows Q8Gemm multiplies for `rows` rows of x (k floats each): each row
// padded to kp and repeated once per plane. Returns x itself when no copy is
// needed (one plane, k == kp); otherwise fills `buf`.
const float* ExpandRows(const float* x, int rows, int k, int kp, int planes,
                        std::vector<float>& buf);

}  // namespace gufo::models::qwen3_guard::backbone::npu
