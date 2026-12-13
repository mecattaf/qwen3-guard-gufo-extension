// Launch wrappers for the sized GPU backend's own kernels (ops.hip). The
// projections use the donor's shape-generic k::Gemm
// (src/backbone/hip/kernels.hpp); everything else of the layer is here, in
// plain FP32.
//
// Written for this extension (gfx1151, wave32). The arithmetic follows the
// CPU backend (src/backbone/cpu_ops.hpp, cpu_backbone.cpp), which is the
// oracle, operation by operation: the same RMSNorm expression
// w * (x * (1 / sqrt(mean(x^2) + eps))), rotate_half RoPE on angles
// pos * inv_freq in float32, SiLU x / (1 + exp(-x)), softmax attention in
// FP32. Only the GEMM inputs are rounded to BF16 (the donor engine's numerical
// contract). The BF16 rounding (round to nearest even, NaN kept quiet) is the
// donor kernels' F2Bf.
//
// Exactness: every output element is computed by one thread or one
// fixed-order block reduction over its own row's inputs, so a row's result
// depends only on its sequence, never on the other rows of the forward,
// their number, or the order of the sequences (the GEMM has the same
// property; rr_gemm.hpp).
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::qwen3_guard::backbone::hipx::ops {

// resid[r][i] = float(embed[ids[r]][i]); embed packed (row pitch hidden),
// resid row pitch hidden.
void EmbedGather(const std::uint16_t* embed, const std::int32_t* ids,
                 int rows, int hidden, float* resid, hipStream_t stream);

// out[r][i] = bf16(w[i] * (x[r][i] * inv_r)), inv_r = 1 / sqrt(mean(x[r]^2) +
// eps); x row pitch hidden, out row pitch ld_out.
void RmsNormBf16(const float* x, int rows, int hidden, const std::uint16_t* w,
                 float eps, std::uint16_t* out, int ld_out, hipStream_t stream);

// In place on the fp32 q|k|v rows (row pitch ld): every Q head and every K
// head gets its RMSNorm (q_norm / k_norm weights) and then rotate_half RoPE at
// position pos[r]. V is left as it is.
void QkNormRope(float* qkv, int ld, int rows, int heads, int kv_heads,
                const std::uint16_t* q_norm, const std::uint16_t* k_norm,
                const std::int32_t* pos, const float* inv_freq, float eps,
                hipStream_t stream);

// Causal GQA attention in FP32 over the normed, rotated q|k|v rows (row pitch
// ld; Q at 0, K at heads * 128, V at (heads + kv_heads) * 128): the row r
// query of head h attends to the K/V rows seq_start[r] .. seq_start[r] +
// pos[r] of K/V head h / (heads / kv_heads), softmax scaled by 1/sqrt(128);
// the context goes to ctx[r][h * 128 + d] as bf16 (row pitch ld_ctx).
// heads / kv_heads must be 1, 2, 4 or 8.
void Attention(const float* qkv, int ld, int rows, int heads, int kv_heads,
               const std::int32_t* seq_start, const std::int32_t* pos,
               std::uint16_t* ctx, int ld_ctx, hipStream_t stream);

// resid[r][i] += delta[r][i] (both row pitch hidden).
void AddRows(float* resid, const float* delta, int rows, int hidden,
             hipStream_t stream);

// out[r][i] = bf16(silu(gu[r][i]) * gu[r][inter + i]); gu row pitch 2 *
// inter (gate columns then up columns), out row pitch ld_out.
void SiluMul(const float* gu, int rows, int inter, std::uint16_t* out,
             int ld_out, hipStream_t stream);

// out[k][i] = w[i] * (x[row_k][i] * inv) with row_k = keep_row[k] (the
// final norm of the kept rows, fp32, row pitch hidden).
void FinalNorm(const float* resid, const std::int32_t* keep_row, int kept,
               int hidden, const std::uint16_t* w, float eps, float* out,
               hipStream_t stream);

// logits[r * n + j] = hidden[r] . head[id_j] for r < rows, j < n, with id_j =
// ids[j] (or j when ids is null): fp32 hidden rows (pitch `width`), bf16
// head rows (packed, pitch `width`), one fp32 fmaf chain over k = 0 ..
// width - 1 per logit, so a logit is the same whichever other rows and ids
// are asked for. width % 64 == 0.
void HeadRows(const float* hidden, int rows, int width,
              const std::uint16_t* head, const std::int32_t* ids, int n,
              float* logits, hipStream_t stream);

}  // namespace gufo::models::qwen3_guard::backbone::hipx::ops
