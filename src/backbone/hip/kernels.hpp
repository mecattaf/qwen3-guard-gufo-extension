// Launch wrappers for the backbone's HIP kernels (kernels.hip). Host code only
// sees this header.
//
// Copied from gufo src/models/qwen3_reranker/hip/kernels.hpp at 06aea4c2
// (v0.41.0, MIT, Copyright (c) 2026 gufo contributors). Changed: namespace;
// the shape constants, SeqSpec, AttnPlan and BuildAttnPlan moved to the
// host-only plan.hpp (included here); the two-row Head became FinalNorm plus
// HeadRows (label-token logits, or any vocabulary rows). UPSTREAM.md.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

#include "src/backbone/hip/plan.hpp"

namespace gufo::models::qwen3_guard::backbone::hip::k {

// y[tok][n] = sum_k x[tok][k] * w[n][k], fp32 accumulate, bf16 inputs (raw
// uint16 bits), fp32 output (row pitch ldy). Batch-invariant: strictly
// increasing 16-wide WMMA steps over k, no split-K, one tile configuration for
// every `tokens`. n % 128 == 0, k % 32 == 0; ldw and ldx are row pitches in
// elements (multiples of 8). Pitches of k + 64 avoid a 2 KB aliasing penalty in
// the memory system (see docs/internal/models/qwen3-reranker-0.6b/FORWARD.md).
void Gemm(const std::uint16_t* w, const std::uint16_t* x, float* y, int tokens,
          int n, int k, int ldw, int ldx, int ldy, hipStream_t stream);

// resid[t][:] += x w^T, bit-identical to Gemm followed by an fp32 add of the
// result into resid (O and down projections).
void GemmResid(const std::uint16_t* w, const std::uint16_t* x, float* resid,
               int tokens, int n, int k, int ldw, int ldx, int ldr,
               hipStream_t stream);

// GemmResid followed by the row norm: xn_out[t] = bf16(rmsnorm(resid[t]) *
// norm_w) for every row; bit-identical to GemmResid then AddNorm(delta =
// nullptr). n = 1024, k % 64 == 0. counters: ceil(tokens / 256) ints, zero on
// entry, left zero.
void GemmResidNorm(const std::uint16_t* w, const std::uint16_t* x, float* resid,
                   int tokens, int n, int k, int ldw, int ldx, int ldr,
                   int* counters, const std::uint16_t* norm_w,
                   std::uint16_t* xn_out, int ldn, float eps,
                   hipStream_t stream);

// out[t][f] = bf16(silu(gate) * up) with w = [gate (inter rows); up (inter
// rows)]; bit-identical to Gemm + a separate SiLU * mul kernel. out has row
// pitch ldo.
void GemmGateUpSilu(const std::uint16_t* w, const std::uint16_t* x,
                    std::uint16_t* out, int tokens, int inter, int k, int ldw,
                    int ldx, int ldo, hipStream_t stream);

// qkv projection (n = 4096) with qk-norm + RoPE fused in the epilogue: Q goes
// to qf (f16 x 1/sqrt(128), attention tile fragment layout, indexed by
// q_row_slot), K (norm + RoPE, f16) and V (f16) to the key fragment layouts kf,
// vf. kf, vf and qf must be zeroed once per batch.
void GemmQkvPrep(const std::uint16_t* w, const std::uint16_t* x, int tokens,
                 int ldw, int ldx, const std::int32_t* pos,
                 const std::uint16_t* q_norm, const std::uint16_t* k_norm,
                 const float* inv_freq, float eps,
                 const std::int32_t* row_slot_off,
                 const std::int32_t* row_slots, std::uint16_t* kf,
                 std::uint16_t* vf, std::uint32_t nkt, std::uint16_t* qf,
                 const std::int32_t* q_row_slot, hipStream_t stream);

// K (qk-norm + RoPE, f16) and V (f16) from fp32 projections ksrc (K at +0, V at
// +1024, row pitch ld_kv) into kf, vf.
void KvPrepFrag(const float* ksrc, int ld_kv, const std::int32_t* pos,
                const std::uint16_t* k_norm, const float* inv_freq,
                const std::int32_t* row_slot_off, const std::int32_t* row_slots,
                std::uint16_t* kf, std::uint16_t* vf, std::uint32_t nkt,
                int rows, float eps, hipStream_t stream);

// Causal attention over the plan: Q either as fp32 rows (q_f32) or in the tile
// fragment layout (q_frag), bf16 context into out with row pitch ldo (= 2112
// feeds the O GEMM directly). Bit-identical for the two Q forms.
void AttentionPacked(const float* q_f32, const std::uint16_t* q_frag,
                     const std::uint16_t* kf, const std::uint16_t* vf,
                     std::uint16_t* out, const std::uint32_t* tiles,
                     std::uint32_t ntiles, std::uint32_t nkt, int ldo,
                     hipStream_t stream);

// resid[t] = float(embed[ids[t]])  (bf16 -> fp32 is exact)
void EmbedGather(float* resid, const std::uint16_t* embed,
                 const std::int32_t* ids, int tokens, hipStream_t stream);

// For each row r < rows: row = rows_map ? rows_map[r] : r; if (delta)
// resid[row] += delta[r]; out[r] = bf16(resid[row] * rsqrt(mean(resid[row]^2) +
// eps) * w).
void AddNorm(float* resid, const std::int32_t* rows_map, const float* delta,
             const std::uint16_t* w, std::uint16_t* out, int ld_out, int rows,
             float eps, hipStream_t stream);

// Gathers bf16 rows: out[r] = in[rows_map[r]] (kHidden wide; row pitches ld_in,
// ld_out).
void GatherRowsBf16(const std::uint16_t* in, const std::int32_t* rows_map,
                    std::uint16_t* out, int ld_in, int ld_out, int rows,
                    hipStream_t stream);

// Final norm: for kept row r: row = rows_map[r]; resid[row] += delta[r] (when
// delta); hidden_out[r] = the fp32 final-normed row. The donor's Head without
// its two dot products, which HeadRows now computes from hidden_out.
void FinalNorm(float* resid, const std::int32_t* rows_map, const float* delta,
               const std::uint16_t* norm_w, float* hidden_out, int rows,
               float eps, hipStream_t stream);

// Output-projection rows: logits[r * n_ids + j] = hidden[r] . head[id_j] with
// id_j = ids[j] (all rows 0..n_ids-1 when ids is null), fp32 hidden, bf16
// head rows, fp32 sums in the donor head's order (thread T multiplies
// elements T + 256 i with fmaf in order i = 0..3, then the fixed-order block
// sum). One block per id reads that head row once for all `rows`; a logit
// does not depend on which other ids or rows are asked for.
void HeadRows(const float* hidden, int rows, const std::uint16_t* head,
              const std::int32_t* ids, int n_ids, float* logits,
              hipStream_t stream);

}  // namespace gufo::models::qwen3_guard::backbone::hip::k
