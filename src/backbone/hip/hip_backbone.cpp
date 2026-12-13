// Written for this extension; see hip_backbone.hpp. The status mapping
// (kDeviceLost marks the device lost, kFailed is an ordinary failure) follows
// gufo src/models/qwen3_reranker/runner.cpp at 06aea4c2 (MIT, gufo
// contributors).
#include "src/backbone/hip/hip_backbone.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "src/backbone/hip/engine.hpp"
#include "src/backbone/hip/plan.hpp"

namespace gufo::models::qwen3_guard::backbone::hip {
namespace {

class HipState final : public SequenceState {
public:
  explicit HipState(int capacity) : cap(capacity) {}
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

class HipBackbone final : public Backbone {
public:
  HipBackbone(std::unique_ptr<Engine> engine, BackboneOptions options)
      : engine_(std::move(engine)), options_(std::move(options)) {}

  [[nodiscard]] const Config& config() const override {
    return engine_->config();
  }
  [[nodiscard]] Backend backend() const override { return Backend::kHip; }

  [[nodiscard]] std::unique_ptr<SequenceState> NewState(int capacity) override {
    if (capacity <= 0)
      throw std::invalid_argument("state capacity must be positive");
    return std::make_unique<HipState>(capacity);
  }

  [[nodiscard]] std::unique_ptr<SequenceState> Clone(const SequenceState& state,
                                                     int length,
                                                     int capacity) override {
    const auto* s = dynamic_cast<const HipState*>(&state);
    if (s == nullptr)
      throw std::invalid_argument("sequence state belongs to another backend");
    const int n = length < 0 ? s->length() : std::min(length, s->length());
    if (capacity < n)
      throw std::invalid_argument("clone capacity below its length");
    auto out = std::make_unique<HipState>(capacity);
    out->ids.assign(s->ids.begin(), s->ids.begin() + n);
    return out;
  }

  void Truncate(SequenceState& state, int length) override {
    auto* s = dynamic_cast<HipState*>(&state);
    if (s == nullptr)
      throw std::invalid_argument("sequence state belongs to another backend");
    if (length >= 0 && length < s->length())
      s->ids.resize(static_cast<std::size_t>(length));
  }

  bool Forward(SequenceState& state, std::span<const std::int32_t> ids,
               std::span<const int> keep, float* hidden,
               const std::function<bool()>& cancelled) override {
    auto* s = dynamic_cast<HipState*>(&state);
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
      // compute either (a prefix cache entry costs no GPU work here).
      s->ids.insert(s->ids.end(), ids.begin(), ids.end());
      return true;
    }
    std::vector<std::vector<std::int32_t>> seq(1, s->ids);
    seq[0].insert(seq[0].end(), ids.begin(), ids.end());
    const int first = s->length() + keep.front();
    const int keep_last = static_cast<int>(seq[0].size()) - first;
    ScoreOutput out;
    std::string err;
    if (!Check(engine_->Score(seq, keep_last, cancelled, &out, &err, 0, true),
               err))
      return false;
    const std::size_t H = static_cast<std::size_t>(config().hidden);
    for (std::size_t i = 0; i < keep.size(); ++i) {
      const std::size_t row =
          static_cast<std::size_t>(s->length() + keep[i] - first);
      std::copy_n(out.hidden.begin() + static_cast<std::ptrdiff_t>(row * H), H,
                  hidden + i * H);
    }
    s->ids.insert(s->ids.end(), ids.begin(), ids.end());
    return true;
  }

  [[nodiscard]] bool HasOutputHead() const override {
    return engine_->HasOutputHead();
  }

  void Logits(const float* hidden, int rows,
              std::span<const std::int32_t> vocab_ids, float* out) override {
    std::string err;
    if (!engine_->HasOutputHead())
      throw std::logic_error("this backbone was loaded without an output head");
    (void)Check(engine_->Logits(hidden, rows, vocab_ids, out, &err), err);
  }

  [[nodiscard]] bool KeepsKv() const override { return false; }

  bool PrefillLast(std::span<const std::vector<std::int32_t>> seqs,
                   int keep_last, std::size_t shared_prefix,
                   std::span<const std::int32_t> head_ids, float* head_logits,
                   float* hidden,
                   const std::function<bool()>& cancelled) override {
    if (keep_last < 1)
      throw std::invalid_argument("keep_last must be at least 1");
    // Share the prefix only when it is every sequence's canonical boundary
    // (the engine's condition); otherwise run each in full, which gives the
    // same bits (canonical tiling).
    std::size_t shared = 0;
    if (shared_prefix > 0) {
      std::vector<SeqShape> shapes;
      for (const auto& q : seqs)
        shapes.push_back({q.size(), engine_->Boundary(q)});
      if (SharedPrefixValid(seqs, shapes, shared_prefix, keep_last))
        shared = shared_prefix;
    }
    const bool on_device =
        !head_ids.empty() &&
        std::equal(head_ids.begin(), head_ids.end(),
                   options_.readout_ids.begin(), options_.readout_ids.end());
    const bool need_hidden =
        hidden != nullptr || (!head_ids.empty() && !on_device);
    ScoreOutput out;
    std::string err;
    if (!Check(engine_->Score(std::vector<std::vector<std::int32_t>>(
                                  seqs.begin(), seqs.end()),
                              keep_last, cancelled, &out, &err, shared,
                              need_hidden),
               err))
      return false;
    const std::size_t rows = seqs.size() * static_cast<std::size_t>(keep_last);
    if (hidden != nullptr)
      std::copy(out.hidden.begin(), out.hidden.end(), hidden);
    if (on_device)
      std::copy_n(out.head_logits.begin(), rows * head_ids.size(), head_logits);
    else if (!head_ids.empty())
      Logits(out.hidden.data(), static_cast<int>(rows), head_ids, head_logits);
    return true;
  }

  [[nodiscard]] std::size_t WeightBytes() const override {
    return engine_->WeightBytes();
  }
  [[nodiscard]] std::size_t StateBytesPerPosition() const override {
    return sizeof(std::int32_t);
  }
  [[nodiscard]] std::string Describe() const override {
    const Config& c = engine_->config();
    std::ostringstream o;
    o << "hip backend (gfx1151; gufo qwen3_reranker engine): " << c.layers
      << " layers, hidden " << c.hidden << ", heads " << c.heads << "/"
      << c.kv_heads << " x " << c.head_dim
      << ", bf16 GEMM inputs on BF16 weights, f16 K/V, fp32 residual, norms "
         "and head; K/V not kept between calls (re-prefill); output head: "
      << engine_->OutputHeadName() << "; " << engine_->WeightBytes()
      << " weight bytes on the device";
    return o.str();
  }

private:
  std::unique_ptr<Engine> engine_;
  BackboneOptions options_;
};

}  // namespace

std::unique_ptr<Backbone> CreateHipBackbone(const std::string& dir,
                                            const BackboneOptions& options,
                                            std::string* err) {
  EngineOptions eo;
  eo.boundary_prefixes = options.boundary_prefixes;
  eo.output_head = options.output_head;
  eo.prefer_stored_lm_head = options.prefer_stored_lm_head;
  if (options.output_head)
    eo.head_ids = options.readout_ids;
  auto engine = Engine::Create(dir, eo, err);
  if (!engine)
    return nullptr;
  BackboneOptions kept = options;
  if (!options.output_head)
    kept.readout_ids.clear();
  return std::make_unique<HipBackbone>(std::move(engine), std::move(kept));
}

int UsableDeviceCount() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess) {
    (void)hipGetLastError();
    return 0;
  }
  int usable = 0;
  for (int d = 0; d < n; ++d) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, d) == hipSuccess &&
        std::string_view(prop.gcnArchName).substr(0, 7) == "gfx1151")
      ++usable;
  }
  return usable;
}

}  // namespace gufo::models::qwen3_guard::backbone::hip
