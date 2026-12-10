// The request body of the Gen decision provider (POST /v1/systemone on
// `gufo serve decision`, or `gufo decide`).
//
//   {"model": "qwen3guard-gen-0.6b",            optional; checked by Gufo
//    one of:
//      "input": "text" | ["text", ...]          each string is a user prompt
//      "messages": [{"role","content"}, ...]    one conversation
//      "conversations": [[{"role","content"}, ...], ...]
//    "categories": true,     decode the Categories/Refusal lines (default)
//    "strict": false,        Controversial counts as flagged
//    "format": "native" | "openai",
//    "max_new_tokens": 128,  answer budget when decoding categories (1-512)
//    "debug": false}         logits, token counts and answer ids
//
// "input" follows OpenAI's moderation request; a conversation is moderated
// in the mode its last message selects (prompt_moderation when the last
// message is the user's, response moderation otherwise).
#pragma once

#include <gufo/ext/json.hpp>
#include <string>
#include <vector>

#include "src/gen/prompt.hpp"

namespace gufo::models::qwen3_guard::gen {

inline constexpr std::size_t kMaxItems = 64;

enum class Format { kNative, kOpenAi };

struct GenRequest {
  std::vector<std::vector<Message>> items;
  bool categories{true};
  bool strict{false};
  Format format{Format::kNative};
  int max_new_tokens{128};
  bool debug{false};
};

// Throws std::invalid_argument with a message for the client.
[[nodiscard]] GenRequest ParseGenRequest(const json::Value& body);

}  // namespace gufo::models::qwen3_guard::gen
