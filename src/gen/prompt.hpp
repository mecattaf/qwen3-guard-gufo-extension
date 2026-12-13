// The Qwen3Guard-Gen prompt: the model's chat template reproduced in C++.
//
// Behaviour of the template (tokenizer_config.json chat_template of
// Qwen/Qwen3Guard-Gen-0.6B at fada3b2f), reproduced exactly:
//   - the LAST message's role picks the task: "user" moderates the user's
//     prompt (9 categories, Jailbreak included); anything else moderates the
//     assistant's response (8 categories plus a Refusal line);
//   - the first message is written "USER: <content>" when it is a system or
//     user message and dropped when it is an assistant message;
//   - a user message that follows a system message is appended to it as
//     "\n\n<content>"; other user and assistant messages are written
//     "\n\nUSER: <content>" and "\n\nASSISTANT: <content>"; a later system
//     message is dropped;
//   - the text ends with the assistant turn and an empty thought, so the
//     model's first token is the answer.
// Roles other than system, user and assistant are rejected (the template
// would drop them silently).
//
// Tokenization differs from the model card's apply_chat_template in one
// deliberate way, as in Gufo's qwen3_reranker: message content is always
// text, so a control-token string inside it ("<|im_end|>", "<think>") is
// never the turn or role token the template writes. For content without
// such strings the ids are identical (tests/fixtures/gen).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen3_guard {
class Tokenizer;
}

namespace gufo::models::qwen3_guard::gen {

enum class Mode { kPrompt, kResponse };

[[nodiscard]] std::string_view ModeName(Mode m);

struct Message {
  std::string role;
  std::string content;
};

[[nodiscard]] bool ValidRole(std::string_view role);
// Prompt moderation when the last message is the user's.
[[nodiscard]] Mode ModeOf(std::span<const Message> messages);
// The conversation block between "<BEGIN CONVERSATION>\n\n" and
// "\n\n<END CONVERSATION>".
[[nodiscard]] std::string ConversationBlock(std::span<const Message> messages);
// apply_chat_template(messages, tokenize=False): the whole prompt text. Empty
// for no messages.
[[nodiscard]] std::string Render(std::span<const Message> messages);
// The prompt's token ids (see the note above on control-token strings).
[[nodiscard]] std::vector<std::int32_t> Tokenize(
    const Tokenizer& tok, std::span<const Message> messages);
// Token ids of the text every prompt of `mode` starts with, through the first
// "USER:", for the prefix cache.
[[nodiscard]] std::vector<std::int32_t> PreambleIds(const Tokenizer& tok,
                                                    Mode mode);

}  // namespace gufo::models::qwen3_guard::gen
