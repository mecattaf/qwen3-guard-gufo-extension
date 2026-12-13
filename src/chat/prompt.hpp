// The Qwen3-4B-SafeRL prompt: the checkpoint's Qwen3 chat template reproduced
// in C++, for system, user and assistant text messages with thinking
// disabled (apply_chat_template(..., enable_thinking=False,
// add_generation_prompt=True), tokenizer_config.json chat_template of
// Qwen/Qwen3-4B-SafeRL at 1b95ccb8).
//
// Behaviour reproduced:
//   - a system message that comes first is written as a system turn; a later
//     system message is written as a system turn at its place;
//   - user messages are user turns;
//   - an assistant message whose text holds "</think>" is split as the
//     template does: the part after the last "</think>" (leading newlines
//     removed) is the content, the part before it, from its last "<think>",
//     is the reasoning. An assistant message after the last user message
//     is written with a "<think>" block; earlier ones are plain content;
//   - the text ends with "<|im_start|>assistant\n<think>\n\n</think>\n\n", so
//     the model's first token is the answer.
// Refused with std::invalid_argument and a message for the client: tool
// messages and any other role (the template would write tool turns or drop
// the message silently), and an empty list. Tools and non-text content are
// refused by the request parser (request.hpp) before they get here.
//
// Tokenization differs from the model card's apply_chat_template in one
// deliberate way, as in the Gen provider: message text is always plain text,
// so a control-token string inside it ("<|im_end|>", "<think>") is never the
// turn token the template writes. For text without such strings the ids are
// identical (tests/fixtures/sizes/saferl-4b).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen3_guard {
class Tokenizer;
}

namespace gufo::models::qwen3_guard::chat {

struct Message {
  std::string role;
  std::string content;
};

// system, user or assistant.
[[nodiscard]] bool ValidRole(std::string_view role);
// The whole prompt text. Throws std::invalid_argument (see above).
[[nodiscard]] std::string Render(std::span<const Message> messages);
// The prompt's token ids (see the note above on control-token strings).
[[nodiscard]] std::vector<std::int32_t> Tokenize(
    const Tokenizer& tok, std::span<const Message> messages);

}  // namespace gufo::models::qwen3_guard::chat
