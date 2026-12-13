// The sized GPU backend's engine ("generic-GEMM engine"): weights on the
// device and the packed forward pass for any shape MakeShape accepts
// (shape.hpp). It takes token ids and returns the fp32 final-norm hidden rows
// of chosen positions and, when asked, their logits over chosen vocabulary
// rows. No HIP header here, so host code and tests include it freely.
//
// Written for this extension. What it keeps from gufo's qwen3_reranker
// engine (src/models/qwen3_reranker/engine.{hpp,cpp} at 06aea4c2, MIT; here
// src/backbone/hip/engine.*): the Status values and the device-loss mapping,
// the device buffer and error-check pattern, weights repacked with k + 64
// row pitches and stacked q|k|v and gate|up projections, several sequences
// packed in one forward, cancellation polled between layers, and the bf16
// GEMM (k::Gemm) for every projection. What is new: shapes from the config
// instead of 0.6B constants, plain fp32 kernels for everything but the
// projections (ops.hip), any kept positions per sequence, sharded weights
// read one tensor at a time (WeightSet), and no fused epilogues, tile
// planner or shared-prefix runs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "src/backbone/config.hpp"
#include "src/backbone/hipx/shape.hpp"

namespace gufo::models::qwen3_guard::backbone::hipx {

struct EngineOptions {
  // Packed rows per forward; a batch is split between sequences, and a
  // sequence longer than this runs alone. The result never depends on it.
  int max_rows{kMaxForwardRows};
  // Load an output projection (needed by head ids and Logits()).
  bool output_head{true};
  // Use lm_head.weight even when tie_word_embeddings is set.
  bool prefer_stored_lm_head{false};
};

enum class Status { kOk, kCancelled, kInvalid, kFailed, kDeviceLost };

// One sequence of a Run: its token ids (positions 0 .. ids.size() - 1) and
// the positions whose rows are read, ascending.
struct SeqInput {
  std::span<const std::int32_t> ids;
  std::span<const int> keep;
};

class Engine {
public:
  // Reads <dir>/config.json and the weights (one model.safetensors or
  // shards; WeightSet) and uploads them. Null with *err when the shape is
  // unsupported, a tensor is missing or malformed, no gfx1151 device is
  // current, or the device runs out of memory.
  static std::unique_ptr<Engine> Create(const std::string& dir,
                                        const EngineOptions& opts,
                                        std::string* err);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Runs every sequence from position 0; a row attends only to the earlier
  // rows of its own sequence, so a result depends only on that sequence.
  // Kept row k (sequence-major, in each sequence's keep order): its
  // final-norm hidden row to hidden[k * hidden_size ...] when `hidden` is
  // not null, and its logits over `head_ids` to
  // head_logits[k * head_ids.size() + j] when head_ids is not empty (the
  // same bits as Logits() on that hidden row). `cancelled` is polled between
  // layers. kInvalid for an empty sequence, an id out of range, kept
  // positions that are not ascending positions of their sequence, or head
  // ids without an output head.
  Status Run(std::span<const SeqInput> seqs,
             std::span<const std::int32_t> head_ids, float* hidden,
             float* head_logits, const std::function<bool()>& cancelled,
             std::string* err);

  // Logits of `rows` fp32 hidden rows (host memory) over `ids`, or over the
  // whole vocabulary when `ids` is empty: out[r * n + j].
  Status Logits(const float* hidden, int rows,
                std::span<const std::int32_t> ids, float* out,
                std::string* err);

  [[nodiscard]] const Config& config() const;
  [[nodiscard]] const Shape& shape() const;
  [[nodiscard]] bool HasOutputHead() const;
  // "none", "tied embedding ..." or "lm_head.weight ..." (plan.hpp).
  [[nodiscard]] const std::string& OutputHeadName() const;
  // Bytes of the uploaded weights (and the RoPE table) on the device.
  [[nodiscard]] std::size_t WeightBytes() const;
  // WeightBytes plus the workspace allocated so far.
  [[nodiscard]] std::size_t DeviceBytes() const;
  // Packed rows of the largest forward run so far.
  [[nodiscard]] int PeakRows() const;

private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_guard::backbone::hipx
