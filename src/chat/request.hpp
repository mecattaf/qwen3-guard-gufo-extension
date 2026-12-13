// The request and reply of the SafeRL completion provider (POST /v1/systemone
// on `gufo serve decision`, or `gufo decide`). Not an OpenAI chat endpoint.
//
//   {"model": "qwen3-4b-saferl",          optional; checked by Gufo
//    "messages": [{"role": "system"|"user"|"assistant", "content": "text"}, ...],
//    "max_new_tokens": 128}               1-256, greedy decoding
//
// Reply:
//   {"text": "...", "finish_reason": "stop" | "length",
//    "usage": {"prompt_tokens": N, "completion_tokens": M}}
//
// Tools, tool messages, non-text content, streaming and sampling controls are
// refused with an error that says so: the provider is one bounded greedy
// completion, not a chat-completions server.
#pragma once

#include <gufo/ext/json.hpp>
#include <string>
#include <vector>

#include "src/chat/prompt.hpp"

namespace gufo::models::qwen3_guard::chat {

inline constexpr int kDefaultMaxNewTokens = 128;
inline constexpr int kMaxNewTokensLimit = 256;

struct ChatRequest {
  std::vector<Message> messages;
  int max_new_tokens{kDefaultMaxNewTokens};
};

// Throws std::invalid_argument with a message for the client.
[[nodiscard]] ChatRequest ParseChatRequest(const json::Value& body);

// The reply object of the header. `finish_reason` is "stop" or "length".
[[nodiscard]] json::Value ReplyJson(const std::string& text,
                                    const std::string& finish_reason,
                                    long long prompt_tokens,
                                    long long completion_tokens);

}  // namespace gufo::models::qwen3_guard::chat
