// Host-only planning for the sized GPU backend (src/backbone/hipx): which
// output projection is uploaded, the device weight buffers and the tensor
// copies into them, the RoPE frequencies, the packed row layout of a forward,
// the split of a batch into forwards, and the device bytes. No HIP header is
// included: this file is part of gufo_qwen3_guard_backbone, and
// tests/hipx_plan_test.cpp checks it on the CPU against the real checkpoint
// headers.
//
// Written for this extension. The weight stacking (q, k, v rows in one
// matrix; gate then up rows in one matrix) and the k + 64 row pitches are
// those of gufo's qwen3_reranker engine (src/models/qwen3_reranker/engine.cpp
// at 06aea4c2, MIT; here src/backbone/hip/plan.cpp, PlanWeights), sized from
// the runtime Shape instead of the 0.6B constants.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/backbone/hipx/shape.hpp"

namespace gufo::models::qwen3_guard::backbone::hipx {

// ---------------------------------------------------------------------------
// Output projection

enum class HeadKind {
  kNone,       // no output head (BackboneOptions::output_head false: Stream)
  kEmbedding,  // the tied embedding; a stored lm_head.weight is not uploaded
  kStored,     // lm_head.weight
};
struct HeadChoice {
  HeadKind kind{HeadKind::kNone};
  std::string describe;
};
// Mirrors the CPU backend (cpu_backbone.cpp, Load): without `output_head`
// none; with tie_word_embeddings the embedding, as transformers ties it,
// unless `prefer_stored` and lm_head.weight exists; without it the stored
// lm_head.weight, which must exist (false with *err otherwise).
bool ChooseHead(const Shape& s, bool output_head, bool has_stored_lm_head,
                bool prefer_stored, HeadChoice* out, std::string* err);

// ---------------------------------------------------------------------------
// Weights

enum class Buf {
  kEmbed,      // V x H, packed (gathered, and the tied head)
  kFinalNorm,  // H
  kHead,       // lm_head.weight, V x H packed, when HeadKind::kStored
  kInNorm,     // H, per layer
  kPostNorm,   // H
  kQNorm,      // head_dim
  kKNorm,      // head_dim
  kQkv,        // q, k, v rows stacked: QkvWidth() x LdH()
  kO,          // H x LdQ()
  kGateUp,     // gate rows then up rows: 2I x LdH()
  kDown,       // H x LdI()
};
[[nodiscard]] const char* BufName(Buf b);

// One device buffer of rows x ld bf16 elements. `pitched` buffers are zeroed
// before their rows are copied in (the padding columns are never read).
struct BufferPlan {
  Buf buf;
  int layer;  // -1 for the model-wide buffers
  std::uint64_t rows;
  std::uint64_t ld;
  bool pitched;
  [[nodiscard]] std::uint64_t Elements() const { return rows * ld; }
};
// One checkpoint tensor copied byte for byte into a buffer: `rows` x `cols`
// starting at row `row0`, rows `ld` elements apart (ld == cols: packed).
struct CopyPlan {
  std::string tensor;
  std::vector<std::uint64_t> shape;  // as stored
  Buf buf;
  int layer;
  std::uint64_t row0, rows, cols, ld;
};
struct WeightPlan {
  std::vector<BufferPlan> buffers;
  std::vector<CopyPlan> copies;
  std::uint64_t bf16_bytes{0};      // all buffers
  std::uint64_t inv_freq_bytes{0};  // the fp32 RoPE frequency table
  [[nodiscard]] std::uint64_t Bytes() const {
    return bf16_bytes + inv_freq_bytes;
  }
};
// Every tensor the forward reads, once each, into its buffer: the embedding,
// the final norm, the output projection when `head` is kStored, and the
// eleven tensors of every layer. Nothing else of the checkpoint (a tied
// model's stored lm_head.weight, Stream's guard heads) is uploaded.
WeightPlan PlanWeights(const Shape& s, const HeadChoice& head);

// transformers' default RoPE inverse frequencies, in float32 exactly as the
// CPU backend computes them: 1 / base ** (2i / head_dim), i < head_dim / 2.
std::vector<float> InvFreq(const Shape& s);

// ---------------------------------------------------------------------------
// Packed forwards

// One sequence of a forward: its length (positions 0 .. len - 1) and the
// positions whose final-norm hidden rows are read (ascending).
struct SeqRows {
  std::size_t len{0};
  std::vector<int> keep;
};

// The packed rows of one forward: the sequences back to back, each a
// contiguous row range. A row attends to the rows seq_start[r] ..
// seq_start[r] + pos[r] (its own sequence, up to itself), so nothing a row
// computes depends on the other sequences of the forward.
struct RowLayout {
  int rows{0};
  std::vector<std::int32_t> seq_start;  // row -> first row of its sequence
  std::vector<std::int32_t> pos;        // row -> position in its sequence
  // Kept row k (sequence-major, each sequence's keep order) -> packed row.
  std::vector<std::int32_t> keep_row;
};
// Throws std::invalid_argument for an empty sequence or kept positions that
// are not ascending positions of their sequence.
RowLayout PlanRows(std::span<const SeqRows> seqs);

// Consecutive sequences [first, second) per forward, at most `max_rows`
// packed rows each; a sequence longer than max_rows runs alone.
std::vector<std::pair<std::size_t, std::size_t>> PlanForwards(
    std::span<const SeqRows> seqs, std::size_t max_rows);

// Elements of each device workspace buffer for one forward of `rows` packed
// rows, `kept` kept rows and `head_ids` logits per kept row.
struct Workspace {
  std::size_t ids{0}, seq_start{0}, pos{0}, keep{0}, head_ids{0};  // int32
  // fp32: the residual stream (rows x H); the GEMM output (rows x the widest
  // of qkv, gate|up and H: q, k, v for attention, then the O output, the
  // gate|up output, the down output); kept hidden rows; head logits.
  std::size_t resid{0}, big{0}, hidden{0}, logits{0};
  // bf16 GEMM inputs: normed rows (pitch LdH), attention context (LdQ),
  // SiLU(gate) * up (LdI).
  std::size_t xn{0}, ctx{0}, act{0};
  [[nodiscard]] std::size_t Bytes() const;
};
Workspace CountWorkspace(const Shape& s, int rows, int kept, int head_ids);

}  // namespace gufo::models::qwen3_guard::backbone::hipx
