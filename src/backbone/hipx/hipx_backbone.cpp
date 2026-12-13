// Written for this extension; see hipx_backbone.hpp. The state, Clone,
// Truncate, Forward and status mapping repeat src/backbone/hip/hip_backbone.cpp
// (this extension), whose status mapping follows gufo
// src/models/qwen3_reranker/runner.cpp at 06aea4c2 (MIT, gufo contributors).
#include "src/backbone/hipx/hipx_backbone.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/backbone/hipx/engine.hpp"

namespace gufo::models::qwen3_guard::backbone::hipx {
namespace {

class HipxState final : public SequenceState {
public:
  explicit HipxState(int capacity) : cap(capacity) {}
  [[nodiscard]] int length() const override {
    return static_cast<int>(ids.size());
  }
  [[nodiscard]] int capacity() const override { return cap; }
  [[nodiscard]] std::size_t bytes() const override {
    return ids.size() * sizeof(std::int32_t);
  }
  std::vector<std::int32_t> ids;
  int cap{0};
};

// Throws for every status but kOk; false for kCancelled.
bool Check(Status st, const std::string& err) {
  switch (st) {
    case Status::kOk:
      return true;
    case Status::kCancelled:
      return false;
    case Status::kInvalid:
      throw std::invalid_argument(err);
    case Status::kDeviceLost:
      throw DeviceLostError(err);
    case Status::kFailed:
      break;
  }
  throw std::runtime_error(err);
}

class HipxBackbone final : public Backbone {
public:
  explicit HipxBackbone(std::unique_ptr<Engine> engine)
      : engine_(std::move(engine)) {}

  [[nodiscard]] const Config& config() const override {
    return engine_->config();
  }
  [[nodiscard]] Backend backend() const override { return Backend::kHip; }

  [[nodiscard]] std::unique_ptr<SequenceState> NewState(int capacity) override {
    if (capacity <= 0)
      throw std::invalid_argument("state capacity must be positive");
    return std::make_unique<HipxState>(capacity);
  }

  [[nodiscard]] std::unique_ptr<SequenceState> Clone(const SequenceState& state,
                                                     int length,
                                                     int capacity) override {
    const auto* s = dynamic_cast<const HipxState*>(&state);
    if (s == nullptr)
      throw std::invalid_argument("sequence state belongs to another backend");
    const int n = length < 0 ? s->length() : std::min(length, s->length());
    if (capacity < n)
      throw std::invalid_argument("clone capacity below its length");
    auto out = std::make_unique<HipxState>(capacity);
    out->ids.assign(s->ids.begin(), s->ids.begin() + n);
    return out;
  }

  void Truncate(SequenceState& state, int length) override {
    auto* s = dynamic_cast<HipxState*>(&state);
    if (s == nullptr)
      throw std::invalid_argument("sequence state belongs to another backend");
    if (length >= 0 && length < s->length())
      s->ids.resize(static_cast<std::size_t>(length));
  }

  bool Forward(SequenceState& state, std::span<const std::int32_t> ids,
               std::span<const int> keep, float* hidden,
               const std::function<bool()>& cancelled) override {
    auto* s = dynamic_cast<HipxState*>(&state);
    if (s == nullptr)
      throw std::invalid_argument("sequence state belongs to another backend");
    if (s->length() + static_cast<int>(ids.size()) > s->capacity())
      throw std::invalid_argument("the sequence would exceed its capacity");
    for (const std::int32_t id : ids)
      if (id < 0 || id >= config().vocab)
        throw std::invalid_argument("token id out of range");
    for (std::size_t i = 0; i < keep.size(); ++i)
      if (keep[i] < 0 || keep[i] >= static_cast<int>(ids.size()) ||
          (i > 0 && keep[i] <= keep[i - 1]))
        throw std::invalid_argument("kept rows must be ascending new rows");
    if (keep.empty()) {
      // Nothing to read: the state is token ids, so there is nothing to
      // compute either.
      s->ids.insert(s->ids.end(), ids.begin(), ids.end());
      return true;
    }
    std::vector<std::int32_t> seq = s->ids;
    seq.insert(seq.end(), ids.begin(), ids.end());
    std::vector<int> at(keep.size());
    for (std::size_t i = 0; i < keep.size(); ++i)
      at[i] = s->length() + keep[i];
    const SeqInput in{seq, at};
    std::string err;
    if (!Check(engine_->Run(std::span<const SeqInput>(&in, 1), {}, hidden,
                            nullptr, cancelled, &err),
               err))
      return false;
    s->ids.insert(s->ids.end(), ids.begin(), ids.end());
    return true;
  }

  [[nodiscard]] bool HasOutputHead() const override {
    return engine_->HasOutputHead();
  }

  void Logits(const float* hidden, int rows,
              std::span<const std::int32_t> vocab_ids, float* out) override {
    if (!engine_->HasOutputHead())
      throw std::logic_error("this backbone was loaded without an output head");
    std::string err;
    (void)Check(engine_->Logits(hidden, rows, vocab_ids, out, &err), err);
  }

  [[nodiscard]] bool KeepsKv() const override { return false; }

  // Every sequence runs in full (the shared prefix is recomputed: a row's
  // result depends only on its own sequence, so it is the same either way);
  // head ids, any of them, are read on the device in the same pass.
  bool PrefillLast(std::span<const std::vector<std::int32_t>> seqs,
                   int keep_last, std::size_t shared_prefix,
                   std::span<const std::int32_t> head_ids, float* head_logits,
                   float* hidden,
                   const std::function<bool()>& cancelled) override {
    (void)shared_prefix;
    if (keep_last < 1)
      throw std::invalid_argument("keep_last must be at least 1");
    if (!head_ids.empty() && !engine_->HasOutputHead())
      throw std::logic_error("this backbone was loaded without an output head");
    const std::size_t kl = static_cast<std::size_t>(keep_last);
    std::vector<std::vector<int>> keeps(seqs.size());
    std::vector<SeqInput> in(seqs.size());
    for (std::size_t i = 0; i < seqs.size(); ++i) {
      const auto& q = seqs[i];
      if (q.size() < kl)
        throw std::invalid_argument("sequence " + std::to_string(i) +
                                    " is shorter than the rows to read");
      keeps[i].resize(kl);
      for (std::size_t j = 0; j < kl; ++j)
        keeps[i][j] = static_cast<int>(q.size() - kl + j);
      in[i] = SeqInput{q, keeps[i]};
    }
    std::string err;
    return Check(engine_->Run(in, head_ids, hidden,
                              head_ids.empty() ? nullptr : head_logits,
                              cancelled, &err),
                 err);
  }

  [[nodiscard]] std::size_t WeightBytes() const override {
    return engine_->WeightBytes();
  }
  [[nodiscard]] std::size_t StateBytesPerPosition() const override {
    return sizeof(std::int32_t);
  }
  [[nodiscard]] std::string Describe() const override {
    const Shape& s = engine_->shape();
    std::ostringstream o;
    o << "hip sized backend (gfx1151; generic-GEMM engine, " << s.size
      << "): " << s.layers << " layers, hidden " << s.hidden << ", heads "
      << s.heads << "/" << s.kv_heads << " x " << s.head_dim
      << ", intermediate " << s.inter
      << "; bf16 GEMM inputs on BF16 weights (gufo qwen3_reranker GEMM), "
         "fp32 residual, norms, RoPE, attention and head; K/V not kept "
         "between calls (re-prefill); at most "
      << kMaxForwardRows << " rows per forward; output head: "
      << engine_->OutputHeadName() << "; " << engine_->WeightBytes()
      << " weight bytes on the device";
    return o.str();
  }

private:
  std::unique_ptr<Engine> engine_;
};

}  // namespace

std::unique_ptr<Backbone> CreateSizedHipBackbone(const std::string& dir,
                                                 const BackboneOptions& options,
                                                 std::string* err) {
  EngineOptions eo;
  eo.output_head = options.output_head;
  eo.prefer_stored_lm_head = options.prefer_stored_lm_head;
  auto engine = Engine::Create(dir, eo, err);
  if (!engine)
    return nullptr;
  return std::make_unique<HipxBackbone>(std::move(engine));
}

}  // namespace gufo::models::qwen3_guard::backbone::hipx
