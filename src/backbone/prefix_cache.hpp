// K/V of fixed token prefixes, computed once and copied into every sequence
// that starts with one of them (the guard prompts share a ~250-token policy
// preamble).
//
// A copy is exact: the backbone's result for a token depends only on the
// tokens before it (backbone.hpp, Forward), so a sequence started from a
// stored prefix gives the same bits as one computed from its first token.
// The match is on token ids, so it holds whatever the tokenizer does at the
// boundary between the preamble and the request text.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard::backbone {

class PrefixCache {
public:
  explicit PrefixCache(Backbone& backbone) : backbone_(backbone) {}

  // Computes and keeps the K/V of `ids`. Returns false when cancelled.
  bool Add(std::span<const std::int32_t> ids,
           const std::function<bool()>& cancelled = {});

  struct Start {
    std::unique_ptr<SequenceState> state;
    int reused{0};  // positions taken from a stored prefix
  };
  // A new state with room for `capacity` positions, holding the longest
  // common prefix of `ids` with a stored entry, at most `max_reuse` long.
  [[nodiscard]] Start Begin(std::span<const std::int32_t> ids, int max_reuse,
                            int capacity);

  [[nodiscard]] std::size_t size() const { return entries_.size(); }

private:
  struct Entry {
    std::vector<std::int32_t> ids;
    std::unique_ptr<SequenceState> state;
  };
  Backbone& backbone_;
  std::vector<Entry> entries_;
};

}  // namespace gufo::models::qwen3_guard::backbone
