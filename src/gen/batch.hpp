// The input side of a batch of Gen verdicts on a backbone that prefills many
// sequences at once (the hip backend; GenModel's re-prefill path): each
// conversation's prompt ids, the sequence "prompt + Safety:" whose last rows
// the verdict reads, and the groups that share a policy preamble, so the
// preamble runs once per group. Host code only, shared by every backend, so
// the CPU tests check that the hip path reads exactly the prompt, ids and
// label tokens the CPU backend reads (tests/hip_inputs_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/gen/labels.hpp"
#include "src/gen/prompt.hpp"

namespace gufo::models::qwen3_guard {
class Tokenizer;
}

namespace gufo::models::qwen3_guard::gen {

struct BatchItem {
  Mode mode{Mode::kPrompt};
  std::vector<std::int32_t> prompt;  // Tokenize(messages)
  std::vector<std::int32_t> seq;     // prompt, then labels.prefix ("Safety:")
  std::size_t group{0};
};

// Items whose prompts start with the same preamble (or with none:
// shared == 0), in order of first appearance.
struct BatchGroup {
  std::size_t shared{0};
  std::vector<std::size_t> items;
};

struct VerdictBatch {
  std::vector<BatchItem> items;
  std::vector<BatchGroup> groups;
  // Rows read per sequence: the last prompt token, then each "Safety:" token
  // (the last one predicts the label).
  int keep_last{0};
};

// `preambles` are PreambleIds of both modes. Checks every conversation as
// GenModel::Classify does (no messages, a bad role, a prompt that leaves no
// room for `answer_room` answer tokens within `max_context`) and throws
// std::invalid_argument, prefixed "input <i>: " when there are several.
[[nodiscard]] VerdictBatch BuildVerdictBatch(
    const Tokenizer& tok, const LabelTokens& labels,
    std::span<const std::vector<std::int32_t>> preambles,
    std::span<const std::vector<Message>> items, int max_context,
    int answer_room);

// The tokens a sequence must hold beyond its prompt for `categories` with
// `max_new_tokens` (Classify's rule): the prefix and the label at least.
[[nodiscard]] int AnswerRoom(const LabelTokens& labels, bool categories,
                             int max_new_tokens);

}  // namespace gufo::models::qwen3_guard::gen
