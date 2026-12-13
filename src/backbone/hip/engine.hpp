// Qwen3 backbone engine on the GPU: weights, device buffers and the packed
// forward pass. No Gufo dependency beyond <gufo/ext/safetensors.hpp>: it takes
// token ids and returns fp32 logits of chosen vocabulary rows (and the final
// hidden rows) at the last positions of each sequence.
//
// Adapted from gufo src/models/qwen3_reranker/engine.hpp at 06aea4c2 (v0.41.0,
// MIT, Copyright (c) 2026 gufo contributors). Changed for Qwen3Guard-Gen:
// - the readout is the logits of EngineOptions::head_ids (the guard's label
//   tokens) instead of the yes/no margin, at the last `keep_last` rows of
//   each sequence instead of the last one, from the output projection the
//   config names (the tied embedding, or lm_head.weight);
// - the canonical boundary is the longest of EngineOptions::boundary_prefixes
//   (the policy preambles) a sequence starts with, instead of a marker;
// - the configuration and shape check are the backbone's (config.hpp);
// - Logits() reads any vocabulary rows for host-supplied hidden rows.
// last_layer_trim, the packed batching, shared_prefix and the device-loss
// status mapping are kept. UPSTREAM.md lists every change.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/backbone/config.hpp"

namespace gufo::models::qwen3_guard::backbone::hip {

// The runner uses the defaults. The tests change them to check that every
// setting returns the same bits.
struct EngineOptions {
  // Tokens per forward; a longer sequence runs alone.
  int max_batch_tokens{49152};
  // Attention key slots per forward (2 KiB of K and 2 KiB of V each). Every
  // sequence holds its own copy of the keys it reads: a shared prefix runs
  // once but is copied into each sequence's slots, and with the trimmed last
  // layer each kept row owns the keys up to it. A sequence over the budget
  // runs alone.
  int max_kv_slots{98304};
  // Exact: the last layer's Q, attention, O and FFN run only for the kept
  // rows.
  bool last_layer_trim{true};
  // Per-stage GPU timing (adds events; sums into Profile()).
  bool profile{false};
  // Canonical tiling: every sequence's query tiles are split at its own
  // boundary, the length of the longest of these prefixes it starts with, so
  // a prefix row runs the identical tile and WMMA sequence whether the prefix
  // is shared or recomputed per sequence. The guard passes the policy
  // preambles of both moderation modes.
  std::vector<std::vector<std::int32_t>> boundary_prefixes;
  // Output-projection rows read at every kept row (the label tokens).
  std::vector<std::int32_t> head_ids;
  // Load the output projection (needed by head_ids and Logits()).
  bool output_head{true};
  // Use lm_head.weight even when tie_word_embeddings is set (as the CPU
  // backend's BackboneOptions::prefer_stored_lm_head).
  bool prefer_stored_lm_head{false};
};

// Per sequence i and kept row j (the last keep_last positions, in position
// order): head_logits[(i * keep_last + j) * head_ids.size() + c] and, when
// asked for, hidden[(i * keep_last + j) * 1024 ...] (fp32, final-normed).
struct ScoreOutput {
  std::vector<float> head_logits;
  std::vector<float> hidden;
};

enum class Status { kOk, kCancelled, kInvalid, kFailed, kDeviceLost };

class Engine {
public:
  static std::unique_ptr<Engine> Create(const std::string& model_dir,
                                        const EngineOptions& opts,
                                        std::string* err);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Runs each full token sequence from position 0 and reads its last
  // `keep_last` rows. The result for a sequence depends only on its own
  // tokens. `cancelled` is polled between layers.
  //
  // `shared_prefix` > 0 declares that the first `shared_prefix` tokens of every
  // sequence are identical (checked; kInvalid otherwise) and are its canonical
  // boundary, and that every sequence holds shared_prefix + keep_last tokens.
  // The prefix then runs once per micro-batch and its K/V are read by every
  // sequence; the result is bit-identical to running each in full.
  Status Score(const std::vector<std::vector<std::int32_t>>& seqs,
               int keep_last, const std::function<bool()>& cancelled,
               ScoreOutput* out, std::string* err,
               std::size_t shared_prefix = 0, bool want_hidden = false);

  // Logits of `rows` fp32 hidden rows (host memory) over `ids`, or over the
  // whole vocabulary when `ids` is empty: out[r * n + j]. The same dot product
  // as the head_ids readout, so a logit has the same bits either way.
  Status Logits(const float* hidden, int rows, std::span<const std::int32_t> ids,
                float* out, std::string* err);

  // The sequence's canonical boundary (EngineOptions::boundary_prefixes), 0
  // when it starts with none. A shared prefix must have exactly this length
  // for every sequence.
  [[nodiscard]] std::size_t Boundary(
      const std::vector<std::int32_t>& ids) const;

  [[nodiscard]] const Config& config() const;
  [[nodiscard]] bool HasOutputHead() const;
  // "tied embedding" or "lm_head.weight ..." (plan.hpp, ChooseOutputHead).
  [[nodiscard]] const std::string& OutputHeadName() const;
  // Stage name -> accumulated ms (EngineOptions::profile). Cleared by
  // ResetProfile().
  [[nodiscard]] const std::map<std::string, double>& Profile() const;
  void ResetProfile();
  [[nodiscard]] std::size_t WeightBytes() const;
  [[nodiscard]] std::size_t DeviceBytes() const;

private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_guard::backbone::hip
