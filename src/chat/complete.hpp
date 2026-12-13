// Greedy decoding over the Backbone interface, for the SafeRL completion.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "src/backbone/backbone.hpp"
#include "src/tokenizer.hpp"

namespace gufo::models::qwen3_guard::chat {

struct Completion {
  // Generated token ids, without the stop token.
  std::vector<std::int32_t> ids;
  // "stop" when the model emitted <|im_end|> or <|endoftext|>, else "length".
  std::string finish_reason{"length"};
  // True when the caller's cancelled() ended the run; ids hold what was made.
  bool cancelled{false};
};

struct CompleteOptions {
  int max_new_tokens{128};
  // Called with each step's top-1 id and the margin between the two best
  // logits, for the parity test. May be empty.
  std::function<void(std::int32_t id, float margin)> on_step;
  std::function<bool()> cancelled;
};

// Greedy decoding of up to `max_new_tokens` tokens after `prompt`. The state
// is extended one token at a time: with a backend that keeps K/V (cpu) that
// costs one row per step; with one that keeps token ids (hip, KeepsKv()
// false) Forward re-runs the whole sequence itself, so the same calls give
// the same tokens. Ties go to the lowest id. Throws std::invalid_argument for
// an empty prompt or one that does not fit `max_context`, and
// std::runtime_error when the backbone has no output head.
[[nodiscard]] Completion Complete(backbone::Backbone& bb, const Tokenizer& tok,
                                  std::span<const std::int32_t> prompt,
                                  const CompleteOptions& options,
                                  int max_context);

}  // namespace gufo::models::qwen3_guard::chat
