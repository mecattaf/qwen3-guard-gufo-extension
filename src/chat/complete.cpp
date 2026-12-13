// Written for this extension; see complete.hpp.
#include "src/chat/complete.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace gufo::models::qwen3_guard::chat {
namespace {

// Index of the largest logit (lowest on a tie) and the gap to the second.
std::int32_t Top1(const std::vector<float>& logits, float* margin) {
  std::int32_t best = 0;
  float b1 = -std::numeric_limits<float>::infinity();
  float b2 = b1;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (v > b1) {
      b2 = b1;
      b1 = v;
      best = static_cast<std::int32_t>(i);
    } else if (v > b2) {
      b2 = v;
    }
  }
  if (margin != nullptr)
    *margin = b1 - b2;
  return best;
}

}  // namespace

Completion Complete(backbone::Backbone& bb, const Tokenizer& tok,
                    std::span<const std::int32_t> prompt,
                    const CompleteOptions& options, int max_context) {
  if (prompt.empty())
    throw std::invalid_argument("the prompt is empty");
  if (!bb.HasOutputHead())
    throw std::runtime_error("the backbone has no output head");
  const int max_new = std::max(1, options.max_new_tokens);
  if (static_cast<long long>(prompt.size()) + max_new > max_context)
    throw std::invalid_argument(
        "the prompt (" + std::to_string(prompt.size()) + " tokens) and " +
        std::to_string(max_new) + " new tokens exceed the context limit of " +
        std::to_string(max_context) + " tokens");
  const std::size_t hidden_size =
      static_cast<std::size_t>(bb.config().hidden);
  const std::size_t vocab = static_cast<std::size_t>(bb.config().vocab);
  auto state = bb.NewState(static_cast<int>(prompt.size()) + max_new);
  std::vector<float> hidden(hidden_size), logits(vocab);
  const int keep[] = {0};
  Completion out;
  std::vector<std::int32_t> next(prompt.begin(), prompt.end());
  const int keep_last[] = {static_cast<int>(prompt.size()) - 1};
  for (int step = 0; step < max_new; ++step) {
    const std::span<const int> k =
        step == 0 ? std::span<const int>(keep_last) : std::span<const int>(keep);
    if (!bb.Forward(*state, next, k, hidden.data(), options.cancelled)) {
      out.cancelled = true;
      return out;
    }
    bb.Logits(hidden.data(), 1, {}, logits.data());
    float margin = 0;
    const std::int32_t id = Top1(logits, &margin);
    if (options.on_step)
      options.on_step(id, margin);
    if (tok.IsStop(id)) {
      out.finish_reason = "stop";
      return out;
    }
    out.ids.push_back(id);
    next.assign(1, id);
  }
  return out;
}

}  // namespace gufo::models::qwen3_guard::chat
