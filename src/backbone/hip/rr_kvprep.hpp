// Copied from gufo src/models/qwen3_reranker/hip/rr_kvprep.hpp at 06aea4c2
// (v0.41.0, MIT, Copyright (c) 2026 gufo contributors; see
// THIRD_PARTY_NOTICES.md). Changed: namespace and include paths; RowSlots and BuildRowSlots (host)
// moved verbatim to rr_plan.hpp.
// UPSTREAM.md lists every change. Donor notes follow.
//
// rr_kvprep.hpp: K/V preparation written straight into the attention fragment
// layouts (used for the trimmed last layer; the other layers fuse the same
// arithmetic into GemmQkvPrep).
//
// For every packed row r (fp32 projections K at ksrc[r*ld_kv + h*128 + d], V
// at ksrc[r*ld_kv + 1024 + h*128 + d]):
//
//   K: qk-norm + RoPE exactly as rrc::NormRope (one wave per (row, head),
//      lane owns d = lane + 32 i), rounded to f16
//   V: rounded to f16
//
// and stores them into every attention slot that row feeds (rra layout, see
// rr_attn.hpp). An own row feeds one slot; a shared-prefix row feeds one slot
// in each pair's private range (the prefix tail chunk) -- the plan lists them
// in a row -> slots table (CSR). The destination buffers must be zeroed once
// per batch (pad slots are never written): hipMemsetAsync(kf), (vf).
//
// Spec: K = f16(RNE(fp32 qk-norm+RoPE result)). GemmQkvPrep (rr_gemm.hpp)
// runs the same arithmetic in its epilogue, so a trimmed last layer and an
// untrimmed layer produce the same bits (engine test: last-layer trim ==
// untrimmed).
#pragma once
#include <hip/hip_fp16.h>

#include "src/backbone/hip/rr_attn.hpp"
#include "src/backbone/hip/rr_rope.hpp"
namespace gufo::models::qwen3_guard::backbone::hip::rra {
__device__ __forceinline__ uint16_t F2Hp(float f) {
  return __half_as_ushort(__float2half_rn(f));
}
__device__ __forceinline__ size_t KfIndex(uint32_t h, uint32_t nkt,
                                          uint32_t slot, uint32_t d) {
  return ((size_t)((h * nkt + (slot >> 4)) * 8 + (d >> 4))) * 256 +
         (slot & 15) * 16 + (d & 15);
}
__device__ __forceinline__ size_t VfIndex(uint32_t h, uint32_t nkt,
                                          uint32_t slot, uint32_t d) {
  const uint32_t key = slot & 15, m = (key & 1) ? 8 + (key >> 1) : (key >> 1);
  return ((size_t)((h * 8 + (d >> 4)) * nkt + (slot >> 4))) * 256 +
         (d & 15) * 16 + m;
}
// grid = rows, block = 256 (8 waves = 8 kv heads). pos[r] = RoPE position of
// row r. row_slot_off has rows+1 entries.
__global__ __launch_bounds__(256) void KvPrepFragKernel(
    const float* __restrict__ ksrc, int ld_kv, const int32_t* __restrict__ pos,
    const uint16_t* __restrict__ k_norm, const float* __restrict__ inv_freq,
    const int32_t* __restrict__ row_slot_off,
    const int32_t* __restrict__ row_slots, uint16_t* __restrict__ kf,
    uint16_t* __restrict__ vf, uint32_t nkt, float eps) {
  const int lane = threadIdx.x & 31, h = threadIdx.x >> 5;
  const size_t r = blockIdx.x;
  const int s0 = row_slot_off[r], s1 = row_slot_off[r + 1];
  if (s0 == s1)
    return;
  const float* ks = ksrc + r * ld_kv + h * 128;
  float x[4], v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = ks[lane + 32 * i];
    v[i] = ks[1024 + lane + 32 * i];
  }
  rrc::NormRope(x, k_norm, pos[r], inv_freq, eps, lane);
  uint16_t kh[4], vh[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile(
        ""
        : "+v"(x[i]));  // keep the fp32 K value: no mixed-precision FMA with
                        // the f16 convert (spec: f16(RNE(fp32)))
    kh[i] = F2Hp(x[i]);
    vh[i] = F2Hp(v[i]);
  }
  for (int s = s0; s < s1; ++s) {
    const uint32_t slot = (uint32_t)row_slots[s];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kf[KfIndex(h, nkt, slot, lane + 32 * i)] = kh[i];
      vf[VfIndex(h, nkt, slot, lane + 32 * i)] = vh[i];
    }
  }
}
inline void KvPrepFrag(const float* ksrc, int ld_kv, const int32_t* pos,
                       const uint16_t* k_norm, const float* inv_freq,
                       const int32_t* row_slot_off, const int32_t* row_slots,
                       uint16_t* kf, uint16_t* vf, uint32_t nkt, int rows,
                       float eps, hipStream_t st = 0) {
  if (rows > 0)
    KvPrepFragKernel<<<rows, 256, 0, st>>>(ksrc, ld_kv, pos, k_norm, inv_freq,
                                           row_slot_off, row_slots, kf, vf, nkt,
                                           eps);
}
}  // namespace gufo::models::qwen3_guard::backbone::hip::rra
