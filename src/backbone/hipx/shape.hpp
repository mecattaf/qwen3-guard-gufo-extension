// Runtime shape of the sized GPU backend (src/backbone/hipx): the Qwen3 dense
// dimensions read from config.json, the widths and row pitches derived from
// them, and the check that this backend's kernels can run the shape.
// Host-only: no HIP header, so the CPU tests (tests/hipx_plan_test.cpp) use it.
//
// Written for this extension. The row pitch rule (k + 64 elements for every
// bf16 GEMM operand) is the one gufo's qwen3_reranker engine uses
// (src/models/qwen3_reranker at 06aea4c2, MIT; src/backbone/hip/plan.hpp).
#pragma once

#include <string>

#include "src/backbone/config.hpp"

namespace gufo::models::qwen3_guard::backbone::hipx {

// Row pitch padding of every bf16 GEMM operand (weights and activations):
// pitch = k + 64 keeps consecutive rows off a 2 KB stride (donor FORWARD.md).
inline constexpr int kPitchPad = 64;
// The head width the q/k-norm, RoPE and attention kernels are written for
// (one thread per head element).
inline constexpr int kHeadDim = 128;
// Rows per forward. A batch is split into forwards of at most this many
// packed rows, between sequences; a sequence longer than this runs alone.
inline constexpr int kMaxForwardRows = 4096;

struct Shape {
  int layers{0};
  int hidden{0};
  int heads{0};
  int kv_heads{0};
  int head_dim{0};
  int inter{0};
  int vocab{0};
  float eps{1e-6F};
  double rope_theta{1e6};
  bool tied{true};
  std::string size;  // config.hpp SizeName: "0.6b", "4b" or "8b"

  [[nodiscard]] int QWidth() const { return heads * head_dim; }
  [[nodiscard]] int KvWidth() const { return kv_heads * head_dim; }
  // Rows of the stacked q, k, v projection (the qkv GEMM's n).
  [[nodiscard]] int QkvWidth() const { return QWidth() + 2 * KvWidth(); }
  // Q heads per K/V head.
  [[nodiscard]] int Group() const { return heads / kv_heads; }
  // Row pitches (elements) of the bf16 operands, by their k.
  [[nodiscard]] int LdH() const { return hidden + kPitchPad; }  // qkv, gate|up
  [[nodiscard]] int LdQ() const { return QWidth() + kPitchPad; }  // o
  [[nodiscard]] int LdI() const { return inter + kPitchPad; }     // down
};

// The kernels' requirements, independent of the size table: head_dim 128;
// heads a multiple of kv_heads with 1, 2, 4 or 8 Q heads per K/V head (the
// attention kernel's instances); every GEMM output width (qkv, o, gate|up,
// down) a multiple of 128 and every GEMM reduction width (hidden, q width,
// intermediate) a multiple of 64 (k::Gemm's main tile path, which
// src/backbone/hip/rr_gemm.hpp documents); hidden a multiple of 64 (the head
// kernel's k slices); a positive vocabulary, eps and RoPE base. False with
// *why naming the first one that fails.
bool MeetsKernelRequirements(const Config& cfg, std::string* why);

// Fills *out from `cfg`. False with *why when the shape is not in this
// extension's size table (config.hpp SizeName: 0.6B, 4B, 8B) or does not
// meet MeetsKernelRequirements. The provider sends only 4B and 8B here
// (CreateBackbone keeps 0.6B on src/backbone/hip); 0.6B is accepted so the
// device test can compare the two backends on the same checkpoint.
bool MakeShape(const Config& cfg, Shape* out, std::string* why);

}  // namespace gufo::models::qwen3_guard::backbone::hipx
