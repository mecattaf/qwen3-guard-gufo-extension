// The sized GPU backend's own kernels (gfx1151, wave32); see ops.hpp.
// Written for this extension. F2Bf and Bf2F repeat the BF16 conversions of
// gufo's qwen3_reranker kernels (src/backbone/hip/kernels.hip, from gufo
// 06aea4c2, MIT), and BlockSum the fixed-order block reduction of the same
// file (BlockSum256), sized by the wave count.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/backbone/hipx/ops.hpp"
#include "src/backbone/hipx/shape.hpp"

namespace gufo::models::qwen3_guard::backbone::hipx::ops {
namespace {

constexpr int kD = kHeadDim;      // one thread per head element
constexpr int kKeyChunk = 128;    // attention keys per step (one per thread)
constexpr int kHeadIds = 64;      // HeadRows: output ids per block
constexpr int kHeadRowTile = 16;  // HeadRows: hidden rows per block
constexpr int kHeadK = 64;        // HeadRows: k slice staged in LDS

__device__ __forceinline__ float Bf2F(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}
__device__ __forceinline__ std::uint16_t F2Bf(float f) {
  const std::uint32_t b = __float_as_uint(f);
  if ((b & 0x7fffffffU) > 0x7f800000U)
    return static_cast<std::uint16_t>((b >> 16) | 0x40U);
  return static_cast<std::uint16_t>((b + 0x7fffU + ((b >> 16) & 1U)) >> 16);
}
__device__ __forceinline__ float NegInf() { return -__builtin_inff(); }

// Fixed-order sum over a block of NW waves: xor butterfly in each wave, lane
// 0's total per wave, then the waves added in index order by every thread.
template<int NW>
__device__ __forceinline__ float BlockSum(float v, float* sh) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o);
  const int w = static_cast<int>(threadIdx.x) >> 5;
  if ((threadIdx.x & 31U) == 0)
    sh[w] = v;
  __syncthreads();
  float t = sh[0];
#pragma unroll
  for (int i = 1; i < NW; ++i)
    t += sh[i];
  __syncthreads();
  return t;
}

// G independent fixed-order sums (or maxima) over a 128-thread block.
template<int G>
__device__ __forceinline__ void BlockSum128(float (&v)[G], float (&sh)[G][4]) {
#pragma unroll
  for (int h = 0; h < G; ++h) {
    float x = v[h];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      x += __shfl_xor(x, o);
    v[h] = x;
  }
  const int w = static_cast<int>(threadIdx.x) >> 5;
  if ((threadIdx.x & 31U) == 0) {
#pragma unroll
    for (int h = 0; h < G; ++h)
      sh[h][w] = v[h];
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < G; ++h)
    v[h] = ((sh[h][0] + sh[h][1]) + sh[h][2]) + sh[h][3];
  __syncthreads();
}
template<int G>
__device__ __forceinline__ void BlockMax128(float (&v)[G], float (&sh)[G][4]) {
#pragma unroll
  for (int h = 0; h < G; ++h) {
    float x = v[h];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      x = fmaxf(x, __shfl_xor(x, o));
    v[h] = x;
  }
  const int w = static_cast<int>(threadIdx.x) >> 5;
  if ((threadIdx.x & 31U) == 0) {
#pragma unroll
    for (int h = 0; h < G; ++h)
      sh[h][w] = v[h];
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < G; ++h)
    v[h] = fmaxf(fmaxf(sh[h][0], sh[h][1]), fmaxf(sh[h][2], sh[h][3]));
  __syncthreads();
}

__global__ __launch_bounds__(256) void EmbedGatherK(const std::uint16_t* embed,
                                                    const std::int32_t* ids,
                                                    int hidden, float* resid) {
  const std::size_t r = blockIdx.x;
  const std::uint16_t* src =
      embed + static_cast<std::size_t>(ids[r]) * static_cast<std::size_t>(hidden);
  float* dst = resid + r * static_cast<std::size_t>(hidden);
  for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 256)
    dst[i] = Bf2F(src[i]);
}

__global__ __launch_bounds__(256) void RmsNormBf16K(const float* x, int hidden,
                                                    const std::uint16_t* w,
                                                    float eps,
                                                    std::uint16_t* out,
                                                    int ld_out) {
  __shared__ float sh[8];
  const std::size_t r = blockIdx.x;
  const float* xr = x + r * static_cast<std::size_t>(hidden);
  float s = 0.0F;
  for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 256)
    s = fmaf(xr[i], xr[i], s);
  s = BlockSum<8>(s, sh);
  const float inv = 1.0F / sqrtf(s / static_cast<float>(hidden) + eps);
  std::uint16_t* o = out + r * static_cast<std::size_t>(ld_out);
  for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 256)
    o[i] = F2Bf(Bf2F(w[i]) * (xr[i] * inv));
}

__global__ __launch_bounds__(kD) void QkNormRopeK(
    float* qkv, int ld, int heads, int kv_heads, const std::uint16_t* q_norm,
    const std::uint16_t* k_norm, const std::int32_t* pos,
    const float* inv_freq, float eps) {
  __shared__ float sh[4];
  __shared__ float cs[kD / 2];
  __shared__ float sn[kD / 2];
  __shared__ float y[kD];
  const std::size_t r = blockIdx.x;
  const int d = static_cast<int>(threadIdx.x);
  constexpr int half = kD / 2;
  if (d < half) {
    // The CPU backend's angle: float(position) * inv_freq[i], in float32.
    const float a = static_cast<float>(pos[r]) * inv_freq[d];
    cs[d] = cosf(a);
    sn[d] = sinf(a);
  }
  const float wq = Bf2F(q_norm[d]);
  const float wk = Bf2F(k_norm[d]);
  float* row = qkv + r * static_cast<std::size_t>(ld);
  const int nh = heads + kv_heads;  // Q heads, then the K heads right after
  for (int h = 0; h < nh; ++h) {
    float* x = row + static_cast<std::size_t>(h) * kD;
    const float v = x[d];
    const float ss = BlockSum<kD / 32>(v * v, sh);  // also publishes cs, sn
    const float inv = 1.0F / sqrtf(ss / static_cast<float>(kD) + eps);
    const float yn = (h < heads ? wq : wk) * (v * inv);
    y[d] = yn;
    __syncthreads();
    const int i = d & (half - 1);
    // rotate_half: out[i] = a cos - b sin, out[i + half] = b cos + a sin,
    // with a = y[i], b = y[i + half].
    x[d] = d < half ? yn * cs[i] - y[d + half] * sn[i]
                    : yn * cs[i] + y[d - half] * sn[i];
    __syncthreads();  // y is rewritten for the next head
  }
}

// One block per (query row, K/V head): the G query heads that share the K/V
// head, keys in chunks of 128 (one per thread), an online softmax with a
// fixed chunk order (running max, rescaled sum and context), V rows read
// once per chunk for all G heads.
template<int G>
__global__ __launch_bounds__(128) void AttentionK(
    const float* qkv, int ld, int q_width, int kv_width,
    const std::int32_t* seq_start, const std::int32_t* pos,
    std::uint16_t* ctx, int ld_ctx, float scale) {
  __shared__ float sq[G][kD];
  __shared__ float sp[G][kKeyChunk];
  __shared__ float sh[G][4];
  const std::size_t r = blockIdx.x;
  const std::size_t g = blockIdx.y;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t sld = static_cast<std::size_t>(ld);
  const std::size_t s0 = static_cast<std::size_t>(seq_start[r]);
  const int n = pos[r] + 1;
  const float* qrow = qkv + r * sld + g * G * kD;
#pragma unroll
  for (int h = 0; h < G; ++h)
    sq[h][tid] = qrow[h * kD + tid];
  __syncthreads();
  const float* kbase = qkv + s0 * sld + static_cast<std::size_t>(q_width) + g * kD;
  const float* vbase = qkv + s0 * sld +
                       static_cast<std::size_t>(q_width + kv_width) + g * kD;
  float m[G], l[G], o[G];
#pragma unroll
  for (int h = 0; h < G; ++h) {
    m[h] = NegInf();
    l[h] = 0.0F;
    o[h] = 0.0F;
  }
  for (int c0 = 0; c0 < n; c0 += kKeyChunk) {
    const int cn = min(kKeyChunk, n - c0);
    float s[G];
    if (tid < cn) {
      const float4* kr = reinterpret_cast<const float4*>(
          kbase + static_cast<std::size_t>(c0 + tid) * sld);
      float acc[G];
#pragma unroll
      for (int h = 0; h < G; ++h)
        acc[h] = 0.0F;
      for (int q = 0; q < kD / 4; ++q) {
        const float4 k4 = kr[q];
#pragma unroll
        for (int h = 0; h < G; ++h) {
          const float* qh = &sq[h][4 * q];
          acc[h] = fmaf(qh[0], k4.x, acc[h]);
          acc[h] = fmaf(qh[1], k4.y, acc[h]);
          acc[h] = fmaf(qh[2], k4.z, acc[h]);
          acc[h] = fmaf(qh[3], k4.w, acc[h]);
        }
      }
#pragma unroll
      for (int h = 0; h < G; ++h)
        s[h] = acc[h] * scale;
    } else {
#pragma unroll
      for (int h = 0; h < G; ++h)
        s[h] = NegInf();
    }
    float cm[G];
#pragma unroll
    for (int h = 0; h < G; ++h)
      cm[h] = s[h];
    BlockMax128<G>(cm, sh);
    float corr[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
      const float mn = fmaxf(m[h], cm[h]);
      corr[h] = m[h] == NegInf() ? 0.0F : expf(m[h] - mn);
      const float p = tid < cn ? expf(s[h] - mn) : 0.0F;
      sp[h][tid] = p;
      s[h] = p;
      m[h] = mn;
    }
    BlockSum128<G>(s, sh);  // also publishes sp
#pragma unroll
    for (int h = 0; h < G; ++h) {
      l[h] = l[h] * corr[h] + s[h];
      o[h] *= corr[h];
    }
    for (int j = 0; j < cn; ++j) {
      const float v = vbase[static_cast<std::size_t>(c0 + j) * sld +
                            static_cast<std::size_t>(tid)];
#pragma unroll
      for (int h = 0; h < G; ++h)
        o[h] = fmaf(sp[h][j], v, o[h]);
    }
    __syncthreads();  // sp is rewritten by the next chunk
  }
  std::uint16_t* out = ctx + r * static_cast<std::size_t>(ld_ctx) + g * G * kD;
#pragma unroll
  for (int h = 0; h < G; ++h)
    out[h * kD + tid] = F2Bf(o[h] / l[h]);
}

__global__ __launch_bounds__(256) void AddRowsK(float* resid,
                                                const float* delta,
                                                std::size_t n) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
       i < n; i += stride)
    resid[i] += delta[i];
}

__global__ __launch_bounds__(256) void SiluMulK(const float* gu, int inter,
                                                std::uint16_t* out,
                                                int ld_out) {
  const std::size_t r = blockIdx.x;
  const float* g = gu + r * 2 * static_cast<std::size_t>(inter);
  std::uint16_t* o = out + r * static_cast<std::size_t>(ld_out);
  for (int i = static_cast<int>(threadIdx.x); i < inter; i += 256) {
    const float a = g[i];
    o[i] = F2Bf((a / (1.0F + expf(-a))) * g[inter + i]);
  }
}

__global__ __launch_bounds__(256) void FinalNormK(const float* resid,
                                                  const std::int32_t* keep_row,
                                                  int hidden,
                                                  const std::uint16_t* w,
                                                  float eps, float* out) {
  __shared__ float sh[8];
  const std::size_t k = blockIdx.x;
  const float* x = resid + static_cast<std::size_t>(keep_row[k]) *
                               static_cast<std::size_t>(hidden);
  float s = 0.0F;
  for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 256)
    s = fmaf(x[i], x[i], s);
  s = BlockSum<8>(s, sh);
  const float inv = 1.0F / sqrtf(s / static_cast<float>(hidden) + eps);
  float* o = out + k * static_cast<std::size_t>(hidden);
  for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 256)
    o[i] = Bf2F(w[i]) * (x[i] * inv);
}

// Block: 64 output ids x 16 hidden rows; thread t owns id t % 64 and rows
// t / 64 + 4 q (q < 4). The k slices of the hidden rows and of the head rows
// are staged through LDS; every logit is one fmaf chain over k ascending.
__global__ __launch_bounds__(256) void HeadRowsK(const float* hidden, int rows,
                                                 int width,
                                                 const std::uint16_t* head,
                                                 const std::int32_t* ids,
                                                 int n, float* logits) {
  __shared__ float sw[kHeadIds][kHeadK + 1];
  __shared__ float sx[kHeadRowTile][kHeadK];
  __shared__ std::int32_t sid[kHeadIds];
  const int tid = static_cast<int>(threadIdx.x);
  const int j0 = static_cast<int>(blockIdx.x) * kHeadIds;
  const int r0 = static_cast<int>(blockIdx.y) * kHeadRowTile;
  const std::size_t sw_ = static_cast<std::size_t>(width);
  if (tid < kHeadIds) {
    const int j = j0 + tid;
    sid[tid] = j < n ? (ids != nullptr ? ids[j] : j) : -1;
  }
  __syncthreads();
  const int ji = tid & (kHeadIds - 1);
  const int rq = tid / kHeadIds;  // 0 .. 3
  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (int k0 = 0; k0 < width; k0 += kHeadK) {
    for (int e = tid; e < kHeadIds * kHeadK; e += 256) {
      const int i = e / kHeadK, kk = e % kHeadK;
      const std::int32_t id = sid[i];
      sw[i][kk] = id >= 0 ? Bf2F(head[static_cast<std::size_t>(id) * sw_ +
                                      static_cast<std::size_t>(k0 + kk)])
                          : 0.0F;
    }
    for (int e = tid; e < kHeadRowTile * kHeadK; e += 256) {
      const int rr = e / kHeadK, kk = e % kHeadK;
      const int r = r0 + rr;
      sx[rr][kk] = r < rows ? hidden[static_cast<std::size_t>(r) * sw_ +
                                     static_cast<std::size_t>(k0 + kk)]
                            : 0.0F;
    }
    __syncthreads();
    for (int kk = 0; kk < kHeadK; ++kk) {
      const float wv = sw[ji][kk];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        acc[q] = fmaf(sx[rq + 4 * q][kk], wv, acc[q]);
    }
    __syncthreads();
  }
  const int j = j0 + ji;
  if (j >= n)
    return;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int r = r0 + rq + 4 * q;
    if (r < rows)
      logits[static_cast<std::size_t>(r) * static_cast<std::size_t>(n) +
             static_cast<std::size_t>(j)] = acc[q];
  }
}

unsigned Blocks(std::size_t n, std::size_t per) {
  const std::size_t b = (n + per - 1) / per;
  return static_cast<unsigned>(b < (1U << 20) ? b : (1U << 20));
}

}  // namespace

void EmbedGather(const std::uint16_t* embed, const std::int32_t* ids, int rows,
                 int hidden, float* resid, hipStream_t stream) {
  if (rows > 0)
    EmbedGatherK<<<static_cast<unsigned>(rows), 256, 0, stream>>>(embed, ids,
                                                                  hidden, resid);
}

void RmsNormBf16(const float* x, int rows, int hidden, const std::uint16_t* w,
                 float eps, std::uint16_t* out, int ld_out,
                 hipStream_t stream) {
  if (rows > 0)
    RmsNormBf16K<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        x, hidden, w, eps, out, ld_out);
}

void QkNormRope(float* qkv, int ld, int rows, int heads, int kv_heads,
                const std::uint16_t* q_norm, const std::uint16_t* k_norm,
                const std::int32_t* pos, const float* inv_freq, float eps,
                hipStream_t stream) {
  if (rows > 0)
    QkNormRopeK<<<static_cast<unsigned>(rows), kD, 0, stream>>>(
        qkv, ld, heads, kv_heads, q_norm, k_norm, pos, inv_freq, eps);
}

void Attention(const float* qkv, int ld, int rows, int heads, int kv_heads,
               const std::int32_t* seq_start, const std::int32_t* pos,
               std::uint16_t* ctx, int ld_ctx, hipStream_t stream) {
  if (rows <= 0)
    return;
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(kv_heads));
  const int qw = heads * kD, kw = kv_heads * kD;
  // The CPU backend's scale: 1 / sqrt(head_dim) in float32.
  const float scale = 1.0F / sqrtf(static_cast<float>(kD));
  switch (heads / kv_heads) {
    case 1:
      AttentionK<1><<<grid, 128, 0, stream>>>(qkv, ld, qw, kw, seq_start, pos,
                                              ctx, ld_ctx, scale);
      break;
    case 2:
      AttentionK<2><<<grid, 128, 0, stream>>>(qkv, ld, qw, kw, seq_start, pos,
                                              ctx, ld_ctx, scale);
      break;
    case 4:
      AttentionK<4><<<grid, 128, 0, stream>>>(qkv, ld, qw, kw, seq_start, pos,
                                              ctx, ld_ctx, scale);
      break;
    case 8:
      AttentionK<8><<<grid, 128, 0, stream>>>(qkv, ld, qw, kw, seq_start, pos,
                                              ctx, ld_ctx, scale);
      break;
    default:
      break;  // refused at load (MeetsKernelRequirements)
  }
}

void AddRows(float* resid, const float* delta, int rows, int hidden,
             hipStream_t stream) {
  const std::size_t n =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden);
  if (rows > 0 && hidden > 0)
    AddRowsK<<<Blocks(n, 256), 256, 0, stream>>>(resid, delta, n);
}

void SiluMul(const float* gu, int rows, int inter, std::uint16_t* out,
             int ld_out, hipStream_t stream) {
  if (rows > 0)
    SiluMulK<<<static_cast<unsigned>(rows), 256, 0, stream>>>(gu, inter, out,
                                                              ld_out);
}

void FinalNorm(const float* resid, const std::int32_t* keep_row, int kept,
               int hidden, const std::uint16_t* w, float eps, float* out,
               hipStream_t stream) {
  if (kept > 0)
    FinalNormK<<<static_cast<unsigned>(kept), 256, 0, stream>>>(
        resid, keep_row, hidden, w, eps, out);
}

void HeadRows(const float* hidden, int rows, int width,
              const std::uint16_t* head, const std::int32_t* ids, int n,
              float* logits, hipStream_t stream) {
  if (rows <= 0 || n <= 0)
    return;
  const dim3 grid(static_cast<unsigned>((n + kHeadIds - 1) / kHeadIds),
                  static_cast<unsigned>((rows + kHeadRowTile - 1) / kHeadRowTile));
  HeadRowsK<<<grid, 256, 0, stream>>>(hidden, rows, width, head, ids, n,
                                      logits);
}

}  // namespace gufo::models::qwen3_guard::backbone::hipx::ops
