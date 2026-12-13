// Written for this extension; see request.hpp.
#include "src/chat/request.hpp"

#include <stdexcept>

namespace gufo::models::qwen3_guard::chat {
namespace {

[[noreturn]] void Bad(const std::string& m) {
  throw std::invalid_argument(m);
}

}  // namespace

ChatRequest ParseChatRequest(const json::Value& body) {
  if (!body.is_object())
    Bad("the request must be a JSON object");
  // Keys of the OpenAI chat API that this provider does not implement. A
  // null value is the same as absent.
  static constexpr const char* kRefused[] = {
      "tools",       "tool_choice",       "functions", "function_call",
      "response_format", "temperature",   "top_p",     "top_k",
      "n",           "stop",              "seed",      "logprobs",
      "presence_penalty", "frequency_penalty", "max_tokens",
      "max_completion_tokens"};
  for (const char* key : kRefused)
    if (const json::Value* v = body.find(key); v != nullptr && !v->is_null())
      Bad(std::string("\"") + key +
          "\" is not supported: qwen3-saferl is one bounded greedy completion "
          "(\"messages\" and \"max_new_tokens\"), not an OpenAI chat endpoint");
  if (const json::Value* s = body.find("stream");
      s != nullptr && !s->is_null() && !(s->is_bool() && !s->as_bool()))
    Bad("\"stream\" is not supported: the reply is one JSON object");

  const json::Value* messages = body.find("messages");
  if (messages == nullptr || !messages->is_array() || messages->empty())
    Bad("\"messages\" must be a non-empty array of messages");
  ChatRequest r;
  for (const auto& m : messages->items()) {
    if (!m.is_object())
      Bad("each message must be an object");
    const json::Value* role = m.find("role");
    const json::Value* content = m.find("content");
    if (role == nullptr || !role->is_string())
      Bad("each message needs a string \"role\"");
    if (!ValidRole(role->str()))
      Bad("unsupported role \"" + role->str() +
          "\" (use system, user or assistant; tools are not supported)");
    for (const char* key : {"tool_calls", "tool_call_id", "function_call"})
      if (const json::Value* v = m.find(key); v != nullptr && !v->is_null())
        Bad(std::string("\"") + key + "\" is not supported: tools are refused");
    if (content == nullptr || !content->is_string())
      Bad("each message needs a string \"content\" (only text content is "
          "supported)");
    r.messages.push_back({role->str(), content->str()});
  }
  if (const json::Value* m = body.find("max_new_tokens");
      m != nullptr && !m->is_null()) {
    const double d = m->is_number() ? m->as_double() : -1.0;
    if (!(d >= 1.0 && d <= kMaxNewTokensLimit) ||
        static_cast<double>(static_cast<int>(d)) != d)
      Bad("\"max_new_tokens\" must be an integer from 1 to " +
          std::to_string(kMaxNewTokensLimit));
    r.max_new_tokens = static_cast<int>(d);
  }
  return r;
}

json::Value ReplyJson(const std::string& text, const std::string& finish_reason,
                      long long prompt_tokens, long long completion_tokens) {
  json::Value out = json::Value::object();
  out["text"] = text;
  out["finish_reason"] = finish_reason;
  json::Value usage = json::Value::object();
  usage["prompt_tokens"] = prompt_tokens;
  usage["completion_tokens"] = completion_tokens;
  out["usage"] = std::move(usage);
  return out;
}

}  // namespace gufo::models::qwen3_guard::chat
