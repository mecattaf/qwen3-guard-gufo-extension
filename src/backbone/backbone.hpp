// The Qwen3 dense backbone behind every guard model, as one interface with a
// backend per device.
//
// A backend runs the decoder stack (embedding, 28 layers of RMSNorm, q/k-norm
// GQA attention with RoPE, SwiGLU MLP, final norm) and keeps each sequence's
// K/V. Model code (the Gen verdict, the Stream heads) works on the final
// hidden rows it returns and on the output projection, so the same code runs
// on every backend:
//   cpu  fp32 arithmetic on BF16 weights, the oracle for the others and the
//        fallback when no accelerator is free;
//   hip  Gen on the GPU (gfx1151), the in-tree qwen3_reranker engine and
//        kernels (src/backbone/hip). Written and compiled, not yet run. Its
//        states keep token ids, not K/V: every Forward re-runs the sequence
//        from position 0 (KeepsKv() is false);
//   npu  Stream on the XDNA NPU (src/backbone/npu), after lfm3's npu/
//        backbone: products on gufo's Q8Gemm/BfpGemm programs, host ops in
//        FP32, K/V per state in host memory. Written and compiled, not yet
//        run on an NPU; its number formats are judged on the CPU by an
//        emulation. A row's result depends on its tokens and on its
//        forward's format (forwards of at most 16 rows take the few-row
//        format), not on anything else.
// This header holds no guard types, so other Qwen3 models can reuse it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/npu/gemm.hpp"

namespace gufo::models::qwen3_guard::backbone {

enum class Backend { kCpu, kHip, kNpu };

// Thrown by an accelerator backend when its device or context is gone (a
// sticky fault, the device removed). The device stays unusable for this
// process; the runner refuses later requests instead of retrying.
class DeviceLostError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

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

  // True when Forward keeps each position's K/V in the state, so extending a
  // state costs only the new tokens (cpu). False when the state keeps only
  // token ids and every Forward runs the whole sequence again (hip).
  [[nodiscard]] virtual bool KeepsKv() const { return true; }

  // Independent prefills from position 0, keeping no state. For sequence i
  // and its last `keep_last` positions j (in position order): the final-norm
  // hidden row to hidden[(i * keep_last + j) * hidden_size ...] when `hidden`
  // is not null, and its logits over `head_ids` to
  // head_logits[(i * keep_last + j) * head_ids.size() + c] when `head_ids` is
  // not empty. `shared_prefix` > 0 promises that every sequence starts with
  // the same shared_prefix tokens; a backend may run them once (hip) and the
  // result is the same bits either way. Throws std::invalid_argument for a
  // sequence shorter than keep_last or an id out of range; returns false when
  // cancelled. The default runs Forward on a fresh state per sequence.
  virtual bool PrefillLast(std::span<const std::vector<std::int32_t>> seqs,
                           int keep_last, std::size_t shared_prefix,
                           std::span<const std::int32_t> head_ids,
                           float* head_logits, float* hidden,
                           const std::function<bool()>& cancelled = {});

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
  // For a backend that prefills many sequences together (hip): token prefixes
  // that start many of them (the guard's policy preambles). It splits its
  // attention work at the longest one a sequence starts with (the reranker's
  // canonical tiling), so running a prefix once for a batch gives the same
  // bits as running it per sequence. The cpu backend ignores them.
  std::vector<std::vector<std::int32_t>> boundary_prefixes;
  // The vocabulary rows PrefillLast is asked for most (the label tokens); hip
  // reads them on the device in the same pass. The cpu backend ignores them.
  std::vector<std::int32_t> readout_ids;
  // The npu backend's weight formats: `few` for forwards of at most 16 rows
  // (Stream pushes), `many` above (user turns). Others ignore them.
  npu::NpuFormats npu_formats;
};

using BackboneFactory = std::unique_ptr<Backbone> (*)(
    const std::string& dir, const BackboneOptions& options, std::string* err);

// Backends built outside this library. The hip backend lives in the
// gufo_qwen3_guard_hip target, which only HIP builds have; the npu backend's
// device half in gufo_qwen3_guard_npu (src/backbone/npu/device_gemm.cpp, the
// only code that names gufo::npu). The provider passes their factories in
// (src/provider.cpp). Null: not part of this build.
struct BackendFactories {
  BackboneFactory hip{nullptr};
  // The sized hip backend (src/backbone/hipx): every shape of the size table
  // (config.hpp) other than 0.6B. CreateBackbone uses it for Backend::kHip
  // when the config is not the 0.6B shape. Null: not part of this build.
  BackboneFactory hip_sized{nullptr};
  // Number of usable GPUs for the hip backend (gfx1151). Called only to pick
  // a default backend, never in a build without hip.
  int (*hip_devices)(){nullptr};
  BackboneFactory npu{nullptr};
  // XDNA NPUs present (gufo::npu::ProbeDevices()). When set, the npu factory
  // is called only after it finds one. Tests that pass an emulated npu
  // factory leave it null.
  int (*npu_devices)(){nullptr};
};

// Loads <dir>/config.json and <dir>/model.safetensors onto `options.backend`.
// Returns null with *err when the files are unusable or the backend is not
// part of this build.
[[nodiscard]] std::unique_ptr<Backbone> CreateBackbone(
    const std::string& dir, const BackboneOptions& options, std::string* err,
    const BackendFactories& factories = {});

}  // namespace gufo::models::qwen3_guard::backbone
