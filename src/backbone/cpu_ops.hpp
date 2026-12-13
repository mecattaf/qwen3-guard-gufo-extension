// FP32 host operators of the CPU backend.
//
// Written for this extension; the arithmetic follows the Qwen3 layer of
// transformers' modeling_qwen3.py (Qwen3RMSNorm, rotate_half RoPE, SiLU) and
// the kernels of gufo src/models/qwen3_reranker (06aea4c2, MIT), which the
// CPU backend stands in for. No code copied.
//
// Exactness rule: every output element is one dot product or one elementwise
// expression whose summation order is fixed (16 partial sums over k, then a
// fixed pairwise fold). The result for a token therefore never depends on how
// many rows share a call, which thread computed it, or the thread count; a
// prefix computed once and reused gives the same bits as recomputing it.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace gufo::models::qwen3_guard::backbone::cpu {

inline float Bf16ToF32(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

inline void Bf16RowToF32(const std::uint16_t* src, int n, float* dst) {
  for (int i = 0; i < n; ++i)
    dst[i] = Bf16ToF32(src[i]);
}

// Sum of a[i] * b[i] in a fixed order.
inline float Dot(const float* a, const float* b, int n) {
  float acc[16] = {};
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    for (int j = 0; j < 16; ++j)
      acc[j] += a[k + j] * b[k + j];
  }
  float tail = 0.0F;
  for (; k < n; ++k)
    tail += a[k] * b[k];
  for (int w = 8; w > 0; w >>= 1) {
    for (int j = 0; j < w; ++j)
      acc[j] += acc[j + w];
  }
  return acc[0] + tail;
}

// Qwen3RMSNorm: x * rsqrt(mean(x^2) + eps), then times the weight.
inline void RmsNorm(const float* x, int n, const float* w, float eps,
                    float* out) {
  const float ss = Dot(x, x, n);
  const float inv = 1.0F / std::sqrt(ss / static_cast<float>(n) + eps);
  for (int i = 0; i < n; ++i)
    out[i] = w[i] * (x[i] * inv);
}

// rotate_half RoPE of one head of `dim` values at angle table cos/sin
// (dim / 2 entries each): out[i] = x[i] cos - x[i + h] sin,
// out[i + h] = x[i + h] cos + x[i] sin.
inline void Rope(float* x, int dim, const float* cos, const float* sin) {
  const int h = dim / 2;
  for (int i = 0; i < h; ++i) {
    const float a = x[i], b = x[i + h];
    x[i] = a * cos[i] - b * sin[i];
    x[i + h] = b * cos[i] + a * sin[i];
  }
}

inline float Silu(float x) {
  return x / (1.0F + std::exp(-x));
}

}  // namespace gufo::models::qwen3_guard::backbone::cpu
