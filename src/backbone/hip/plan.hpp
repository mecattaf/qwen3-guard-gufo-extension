// Host-only planning for the HIP backend of the backbone (src/backbone/hip):
// the weight repack layout, the canonical boundary, the micro-batch and K/V
// slot planner, the packed forward layout with its attention sequences, and
// the device byte count. No HIP header is included, so this file is part of
// gufo_qwen3_guard_backbone and the CPU tests check it
// (tests/hip_plan_test.cpp) in builds with and without HIP.
//
// Factored out of gufo src/models/qwen3_reranker/engine.cpp and
// hip/kernels.{hpp,hip} at 06aea4c2 (v0.41.0, MIT, Copyright (c) 2026 gufo
// contributors): the row pitches, the shape constants, SeqSpec, AttnPlan and
// BuildAttnPlan are moved unchanged; the planners repeat the donor's own
// loops, generalized from one scored row per pair to the last `keep_last`
// rows of each sequence. UPSTREAM.md lists every change.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/backbone/config.hpp"

namespace gufo::models::qwen3_guard::backbone::hip {

namespace k {

// The one shape the kernels are written for (Qwen3-0.6B; moved from the
// donor's hip/kernels.hpp).
constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kInter = 3072;
constexpr int kQWidth = kHeads * kHeadDim;     // 2048
constexpr int kKvWidth = kKvHeads * kHeadDim;  // 1024
// Row pitch of the fp32 residual stream (floats). A pitch that is a multiple of
// 4 KB aliases in the memory system (like the GEMM operands).
constexpr int kLdR = kHidden + 32;

// One packed varlen attention batch (see rr_attn.hpp). Sequences own key slots
// (32-aligned); query work is a table of 16-query tiles. Row r of the packed
// K/V rows feeds the slots row_slots[row_slot_off[r] .. row_slot_off[r+1]).
struct SeqSpec {
  int q_row0;     // first query row (index into the Q rows / context rows)
  int q_count;    // queries of this sequence
  int first_pos;  // sequence position of the first query
  int pre_len;  // keys 0..pre_len-1 come from packed rows 0..pre_len-1 (shared
                // prefix)
  int own_row;  // key pre_len + i comes from packed row own_row + i
  int pre_row0 = 0;  // key p < pre_len comes from packed row pre_row0 + p
};
struct AttnPlan {
  std::vector<std::uint32_t>
      tiles;  // 4 words per tile: q_begin, q_count, slot_base, pos0
  std::vector<std::int32_t>
      q_row_slot;  // query row -> tile * 16 + i (Q fragment layout), -1 if none
  std::vector<std::int32_t> row_slot_off;  // rows + 1 entries
  std::vector<std::int32_t> row_slots;
  std::uint32_t ntiles{0};
  std::uint32_t nkt{0};  // key tiles of 16 slots over all sequences
};
// rows = number of packed K/V rows.
AttnPlan BuildAttnPlan(const std::vector<SeqSpec>& seqs, int rows);

}  // namespace k

// Row pitches (elements) of the bf16 GEMM operands: k + 64, which keeps
// consecutive rows off a 2 KB stride (donor FORWARD.md, "Layer order").
// Weights are repacked with the pitch at load; activations are produced with
// it.
constexpr int kLdH = 1024 + 64;  // k = hidden (qkv, gate/up inputs)
constexpr int kLdQ =
    2048 + 64;  // k = heads * head_dim (O input, attention context)
constexpr int kLdI = 3072 + 64;  // k = intermediate (down input)

// ---------------------------------------------------------------------------
// Weights

// Which matrix the logits are read from. Mirrors the CPU backend
// (cpu_backbone.cpp, Load): with tie_word_embeddings the embedding, as
// transformers ties it, unless the stored lm_head.weight is preferred; without
// it the stored lm_head.weight, which must exist.
struct OutputHead {
  bool stored{false};  // lm_head.weight rather than the embedding
  std::string describe;
};
bool ChooseOutputHead(const Config& cfg, bool has_stored_lm_head,
                      bool prefer_stored, OutputHead* out, std::string* err);

enum class WeightBuffer {
  kEmbed,
  kFinalNorm,
  kHead,  // lm_head.weight, when it is used instead of the embedding
  kInNorm,
  kPostNorm,
  kQNorm,
  kKNorm,
  kQkv,     // q, k, v rows stacked, row pitch kLdH
  kO,       // row pitch kLdQ
  kGateUp,  // gate rows then up rows, row pitch kLdH
  kDown,    // row pitch kLdI
};

// One device buffer: `elements` bf16 values; `pitched` buffers are zeroed
// before the rows are copied in (the padding is never read).
struct WeightBufferSize {
  WeightBuffer buffer;
  int layer;  // -1 for the model-wide buffers
  std::uint64_t elements;
  bool pitched;
};
// One tensor copied, byte for byte, into a buffer: `rows` x `cols` starting
// at row `row0`, rows `ld` elements apart (ld == cols for a packed copy).
struct WeightCopy {
  std::string tensor;
  std::vector<std::uint64_t> shape;  // as stored
  WeightBuffer buffer;
  int layer;
  std::uint64_t rows, cols, row0, ld;
};
struct WeightPlan {
  std::vector<WeightBufferSize> buffers;
  std::vector<WeightCopy> copies;
  std::uint64_t bytes{0};  // all buffers
};
// The donor's LoadWeights as data: the same tensors, stacking and pitches,
// plus lm_head.weight when `head.stored`.
WeightPlan PlanWeights(const Config& cfg, const OutputHead& head);

// ---------------------------------------------------------------------------
// Canonical boundary (donor FORWARD.md, "Canonical tiling")

// The length of the longest prefix in `prefixes` that `ids` starts with, 0
// when none does. The guard's prefixes are the policy preambles of the two
// moderation modes (gen/prompt.hpp, PreambleIds): computable from the
// sequence alone, as the donor's "<Document" ">:" marker was.
std::size_t BoundaryOf(std::span<const std::int32_t> ids,
                       const std::vector<std::vector<std::int32_t>>& prefixes);

// ---------------------------------------------------------------------------
// Micro-batches and the packed forward

struct SeqShape {
  std::size_t len{0};
  std::size_t boundary{0};  // BoundaryOf; used when 0 < boundary < len
};

// Key slots a sequence owns in one forward: the full plan's (the donor's
// pair_slots: aligned(len), or aligned(boundary) + aligned(len) when the
// canonical boundary splits it and nothing is shared) or, with the trimmed
// last layer, its keep_last kept rows' (each kept row at position p owns
// aligned(p + 1)), whichever is larger. With keep_last == 1 this is the
// donor's count.
std::size_t SeqSlots(const SeqShape& s, std::size_t shared, int keep_last,
                     bool trim);

// The donor's Score loop: consecutive sequences [first, second) per forward,
// within `max_tokens` packed rows and `max_slots` key slots (the shared
// prefix counted once); a sequence over either budget runs alone.
std::vector<std::pair<std::size_t, std::size_t>> PlanMicroBatches(
    std::span<const SeqShape> seqs, std::size_t shared, int keep_last,
    bool trim, std::size_t max_tokens, std::size_t max_slots);

// The packed layout of one forward (the host half of the donor's
// Engine::Impl::Forward): [shared prefix rows (once)] [seq 0 rest] [seq 1
// rest] ...; positions run 0..n-1 in every sequence.
struct ForwardLayout {
  int rows{0};                           // packed rows T
  std::vector<std::int32_t> row_seq;     // packed row -> sequence
  std::vector<std::int32_t> row_pos;     // packed row -> position
  std::vector<std::int32_t> seq_off;     // sequence -> first own packed row
  // Kept rows, sequence-major, in position order: the last keep_last
  // positions of every sequence.
  std::vector<std::int32_t> keep_row;  // kept row -> packed row
  std::vector<std::int32_t> keep_pos;  // kept row -> position (Q RoPE)
  // Attention sequences of every untrimmed layer (every packed row a query),
  // with each sequence split at its canonical boundary as the donor does, and
  // of the trimmed last layer: one sequence per kept row, a single query at
  // its own position over its own sequence's keys (the donor's trimmed spec,
  // once per kept row). Empty when the trim is off.
  std::vector<k::SeqSpec> full, trim;
};
// `shared` > 0: every sequence starts with the same `shared` tokens and its
// boundary equals `shared`; each sequence then holds at least
// shared + keep_last tokens (the kept rows are its own rows). Throws
// std::invalid_argument when that, or keep_last >= 1 and len >= keep_last,
// does not hold.
ForwardLayout PlanForward(std::span<const SeqShape> seqs, int shared,
                          int keep_last, bool trim);

// True when `shared` may be declared for these sequences (all share the
// prefix tokens, every boundary equals it, every sequence holds
// shared + keep_last tokens); checks the tokens too.
bool SharedPrefixValid(std::span<const std::vector<std::int32_t>> seqs,
                       std::span<const SeqShape> shapes, std::size_t shared,
                       int keep_last);

// Elements of each activation and plan buffer one forward needs (the
// donor's Engine::Impl::Capacity as data), for `rows` packed rows, `kept`
// kept rows and `head_ids` logits per kept row.
struct ActivationCounts {
  std::size_t ncnt, ids, pos, keep, tilepos, zeros;      // int32
  std::size_t tiles, tiles2;                             // uint32
  std::size_t qrs, qrs2, rso, rs, rso2, rs2;             // int32
  std::size_t resid, wide, obuf, hidden, logits;         // fp32
  std::size_t kf, vf, qf, xn, xq, ctx, hbuf;             // bf16 / f16
  [[nodiscard]] std::size_t Bytes() const;
};
ActivationCounts CountActivations(int rows, int kept,
                                  const k::AttnPlan& full,
                                  const k::AttnPlan& trim, int head_ids);

}  // namespace gufo::models::qwen3_guard::backbone::hip
