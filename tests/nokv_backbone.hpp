// Test helper: a backbone with no K/V, like the hip backend (KeepsKv() false).
// Its states hold token ids; every Forward re-runs the whole sequence from
// position 0 on a fresh state of the wrapped CPU backbone and returns the
// kept rows of the new ids only. It records each forward, so a test can count
// forwards and the rows they ran.
#pragma once

#include <algorithm>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/backbone/backbone.hpp"

namespace qwen3_guard_test {

namespace bb = gufo::models::qwen3_guard::backbone;

struct NoKvForward {
  int state_length{0};  // ids already in the state
  int new_rows{0};
  int kept_rows{0};
  int ran_rows{0};  // rows the wrapped backbone ran: the whole sequence
};

struct NoKvLog {
  std::vector<NoKvForward> forwards;
  int created{0};
};
inline NoKvLog g_nokv_log;

class NoKvBackbone final : public bb::Backbone {
public:
  explicit NoKvBackbone(std::unique_ptr<bb::Backbone> inner)
      : inner_(std::move(inner)) {}

  [[nodiscard]] const bb::Config& config() const override {
    return inner_->config();
  }
  [[nodiscard]] bb::Backend backend() const override {
    return bb::Backend::kHip;
  }
  [[nodiscard]] std::unique_ptr<bb::SequenceState> NewState(
      int capacity) override {
    return std::make_unique<IdState>(capacity);
  }
  [[nodiscard]] std::unique_ptr<bb::SequenceState> Clone(
      const bb::SequenceState& state, int length, int capacity) override {
    const auto& s = static_cast<const IdState&>(state);
    auto c = std::make_unique<IdState>(capacity);
    const int n = length < 0 ? s.length() : std::min(length, s.length());
    c->ids.assign(s.ids.begin(), s.ids.begin() + n);
    return c;
  }
  void Truncate(bb::SequenceState& state, int length) override {
    auto& s = static_cast<IdState&>(state);
    if (length < s.length())
      s.ids.resize(static_cast<std::size_t>(length));
  }
  bool Forward(bb::SequenceState& state, std::span<const std::int32_t> ids,
               std::span<const int> keep, float* hidden,
               const std::function<bool()>& cancelled = {}) override {
    auto& s = static_cast<IdState&>(state);
    if (s.length() + static_cast<int>(ids.size()) > s.capacity())
      throw std::invalid_argument("the state is full");
    std::vector<std::int32_t> seq = s.ids;
    seq.insert(seq.end(), ids.begin(), ids.end());
    std::vector<int> kept;
    for (const int k : keep)
      kept.push_back(s.length() + k);
    g_nokv_log.forwards.push_back({s.length(), static_cast<int>(ids.size()),
                                   static_cast<int>(keep.size()),
                                   static_cast<int>(seq.size())});
    if (!kept.empty()) {
      auto fresh = inner_->NewState(static_cast<int>(seq.size()));
      if (!inner_->Forward(*fresh, seq, kept, hidden, cancelled))
        return false;
    }
    s.ids.insert(s.ids.end(), ids.begin(), ids.end());
    return true;
  }
  [[nodiscard]] bool HasOutputHead() const override {
    return inner_->HasOutputHead();
  }
  void Logits(const float* hidden, int rows, std::span<const std::int32_t> ids,
              float* out) override {
    inner_->Logits(hidden, rows, ids, out);
  }
  [[nodiscard]] bool KeepsKv() const override { return false; }
  [[nodiscard]] std::size_t WeightBytes() const override {
    return inner_->WeightBytes();
  }
  [[nodiscard]] std::size_t StateBytesPerPosition() const override {
    return sizeof(std::int32_t);
  }
  [[nodiscard]] std::string Describe() const override {
    return "no-K/V stand-in over: " + inner_->Describe();
  }

private:
  struct IdState final : bb::SequenceState {
    explicit IdState(int cap) : capacity_(cap) {}
    [[nodiscard]] int length() const override {
      return static_cast<int>(ids.size());
    }
    [[nodiscard]] int capacity() const override { return capacity_; }
    [[nodiscard]] std::size_t bytes() const override {
      return ids.size() * sizeof(std::int32_t);
    }
    std::vector<std::int32_t> ids;
    int capacity_;
  };
  std::unique_ptr<bb::Backbone> inner_;
};

// A BackboneFactory (use as hip and hip_sized) wrapping the CPU backend.
inline std::unique_ptr<bb::Backbone> NoKvFactory(
    const std::string& dir, const bb::BackboneOptions& options,
    std::string* err) {
  ++g_nokv_log.created;
  bb::BackboneOptions cpu = options;
  cpu.backend = bb::Backend::kCpu;
  auto inner = bb::CreateBackbone(dir, cpu, err);
  if (!inner)
    return nullptr;
  return std::make_unique<NoKvBackbone>(std::move(inner));
}

inline int OneDevice() { return 1; }
inline int NoDevice() { return 0; }

}  // namespace qwen3_guard_test
