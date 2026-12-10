// The Qwen3 dense backbone behind every guard model, as one interface with a
// backend per device.
//
// A backend runs the decoder stack (embedding, 28 layers of RMSNorm, q/k-norm
// GQA attention with RoPE, SwiGLU MLP, final norm) and keeps each sequence's
// K/V. Model code (the Gen verdict, the Stream heads) works on the final
// hidden rows it returns and on the output projection, so the same code runs
// on every backend:
//   cpu  this release: fp32 arithmetic on BF16 weights, the oracle for the
//        others and the fallback when no accelerator is free;
//   hip  (planned) Gen on the GPU, after the in-tree qwen3_reranker kernels;
//   npu  (planned) Stream on the XDNA NPU, after lfm3's npu/ backbone.
// This header holds no guard types, so other Qwen3 models can reuse it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "src/backbone/config.hpp"

namespace gufo::models::qwen3_guard::backbone {

enum class Backend { kCpu, kHip, kNpu };

[[nodiscard]] std::string_view BackendName(Backend b);
// "cpu", "hip" or "npu".
[[nodiscard]] bool ParseBackend(std::string_view name, Backend* out);

// One sequence's attention state: the K/V of positions [0, length()). Owned by
// the backend that made it; pass it back only to that backend.
class SequenceState {
public:
  virtual ~SequenceState() = default;
  [[nodiscard]] virtual int length() const = 0;
  // Largest length this state may reach.
  [[nodiscard]] virtual int capacity() const = 0;
  // Host or device bytes the state holds now. It never exceeds capacity()
  // times Backbone::StateBytesPerPosition().
  [[nodiscard]] virtual std::size_t bytes() const = 0;
};

class Backbone {
public:
  virtual ~Backbone() = default;

  [[nodiscard]] virtual const Config& config() const = 0;
  [[nodiscard]] virtual Backend backend() const = 0;

  // An empty state that may grow to `capacity` positions.
  [[nodiscard]] virtual std::unique_ptr<SequenceState> NewState(
      int capacity) = 0;
  // A deep copy of the first `length` positions of `state` (all when
  // negative), with room for `capacity` positions.
  [[nodiscard]] virtual std::unique_ptr<SequenceState> Clone(
      const SequenceState& state, int length, int capacity) = 0;
  // Drops the positions at and after `length`.
  virtual void Truncate(SequenceState& state, int length) = 0;

  // Runs `ids` at positions state.length() .. state.length() + ids.size() - 1,
  // appends their K/V to `state`, and writes the final-norm hidden row of each
  // index in `keep` (ascending indices into `ids`) to
  // hidden[i * hidden_size ...]. The result for a row depends only on the
  // tokens up to it, never on how the sequence was split into calls.
  // Throws std::invalid_argument when the state would exceed its capacity or
  // an id is out of range; returns false when `cancelled` (polled between
  // layers) says so, leaving `state` at its length before the call.
  virtual bool Forward(SequenceState& state, std::span<const std::int32_t> ids,
                       std::span<const int> keep, float* hidden,
                       const std::function<bool()>& cancelled = {}) = 0;

  // True when the model has an output projection (lm_head, or the embedding
  // when tied).
  [[nodiscard]] virtual bool HasOutputHead() const = 0;
  // Logits of `rows` hidden rows over the vocabulary ids in `vocab_ids`, or
  // over the whole vocabulary when `vocab_ids` is empty:
  // out[r * n + j], n = vocab_ids.size() or the vocabulary size.
  virtual void Logits(const float* hidden, int rows,
                      std::span<const std::int32_t> vocab_ids, float* out) = 0;

  // Bytes of weights the backend holds.
  [[nodiscard]] virtual std::size_t WeightBytes() const = 0;
  // Bytes one position of a SequenceState takes (its K and V in every
  // layer), so callers can budget states before they grow.
  [[nodiscard]] virtual std::size_t StateBytesPerPosition() const = 0;
  // Human-readable description for logs and diagnostics.
  [[nodiscard]] virtual std::string Describe() const = 0;
};

struct BackboneOptions {
  Backend backend{Backend::kCpu};
  // CPU worker threads; 0 picks min(hardware threads, 16).
  int threads{0};
  // Load the output projection (lm_head or the tied embedding).
  bool output_head{true};
  // Use the checkpoint's lm_head.weight even when tie_word_embeddings is set.
  // Transformers ties the projection to the embedding in that case, so the
  // default follows it; see docs/DESIGN.md "Tied output head".
  bool prefer_stored_lm_head{false};
};

// Loads <dir>/config.json and <dir>/model.safetensors onto `options.backend`.
// Returns null with *err when the files are unusable or the backend is not
// part of this build.
[[nodiscard]] std::unique_ptr<Backbone> CreateBackbone(
    const std::string& dir, const BackboneOptions& options, std::string* err);

}  // namespace gufo::models::qwen3_guard::backbone
