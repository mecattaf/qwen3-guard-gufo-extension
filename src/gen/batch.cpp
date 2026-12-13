// Written for this extension; see batch.hpp.
#include "src/gen/batch.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "src/backbone/hip/plan.hpp"

namespace gufo::models::qwen3_guard::gen {

int AnswerRoom(const LabelTokens& labels, bool categories, int max_new_tokens) {
  const int np = static_cast<int>(labels.prefix.size());
  return std::max(np + 1, categories ? max_new_tokens : 0);
}

VerdictBatch BuildVerdictBatch(const Tokenizer& tok, const LabelTokens& labels,
                               std::span<const std::vector<std::int32_t>> preambles,
                               std::span<const std::vector<Message>> items,
                               int max_context, int answer_room) {
  VerdictBatch b;
  b.keep_last = static_cast<int>(labels.prefix.size()) + 1;
  const std::vector<std::vector<std::int32_t>> prefixes(preambles.begin(),
                                                        preambles.end());
  for (std::size_t i = 0; i < items.size(); ++i) {
    try {
      const std::vector<Message>& messages = items[i];
      if (messages.empty())
        throw std::invalid_argument("the conversation has no messages");
      BatchItem it;
      it.mode = ModeOf(messages);
      it.prompt = Tokenize(tok, messages);
      const int n = static_cast<int>(it.prompt.size());
      if (n + answer_room > max_context)
        throw std::invalid_argument(
            "the prompt is " + std::to_string(n) + " tokens; with room for " +
            std::to_string(answer_room) + " answer tokens it exceeds the " +
            std::to_string(max_context) + "-token context limit");
      it.seq = it.prompt;
      it.seq.insert(it.seq.end(), labels.prefix.begin(), labels.prefix.end());
      // The preamble is shared only when the prompt runs past it, so the kept
      // rows (from the last prompt token on) are the sequence's own.
      std::size_t shared = backbone::hip::BoundaryOf(it.prompt, prefixes);
      if (shared >= it.prompt.size())
        shared = 0;
      // A group's items share their first `shared` tokens (PrefillLast's
      // promise), so the key is those tokens, not only their count: two
      // preambles of one length (none today: 201 and 267 tokens) never mix.
      auto g = std::find_if(b.groups.begin(), b.groups.end(), [&](const BatchGroup& x) {
        if (x.shared != shared)
          return false;
        const std::vector<std::int32_t>& first = b.items[x.items.front()].prompt;
        return std::equal(it.prompt.begin(),
                          it.prompt.begin() + static_cast<std::ptrdiff_t>(shared),
                          first.begin());
      });
      if (g == b.groups.end()) {
        b.groups.push_back({shared, {}});
        g = b.groups.end() - 1;
      }
      it.group = static_cast<std::size_t>(g - b.groups.begin());
      g->items.push_back(i);
      b.items.push_back(std::move(it));
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(
          items.size() > 1 ? "input " + std::to_string(i) + ": " + e.what()
                           : std::string(e.what()));
    }
  }
  return b;
}

}  // namespace gufo::models::qwen3_guard::gen
