// Written for this extension from the Qwen3Guard-Gen chat template (see
// prompt.hpp); the split of template text and request text follows gufo
// src/models/qwen3_reranker/prompt.cpp at 06aea4c2 (MIT).
#include "src/gen/prompt.hpp"

#include <stdexcept>

#include "src/gen/template_text.hpp"
#include "src/tokenizer.hpp"

namespace gufo::models::qwen3_guard::gen {
namespace {

constexpr std::string_view kImStart = "<|im_start|>";
constexpr std::string_view kImEnd = "<|im_end|>";

std::string_view Head(Mode m) {
  return m == Mode::kPrompt ? text::kPromptHead : text::kResponseHead;
}
std::string_view Tail(Mode m) {
  return m == Mode::kPrompt ? text::kPromptTail : text::kResponseTail;
}

// The head begins with "<|im_start|>"; the tail ends with
// "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n". Between them
// lies one run of plain text, which the tokenizer reads as a whole.
std::string_view HeadText(Mode m) {
  std::string_view h = Head(m);
  if (h.substr(0, kImStart.size()) != kImStart)
    throw std::logic_error("template head does not start with <|im_start|>");
  return h.substr(kImStart.size());
}
std::size_t TailSplit(Mode m) {
  const std::size_t at = Tail(m).find(kImEnd);
  if (at == std::string_view::npos)
    throw std::logic_error("template tail has no <|im_end|>");
  return at;
}

}  // namespace

std::string_view ModeName(Mode m) {
  return m == Mode::kPrompt ? "prompt" : "response";
}

bool ValidRole(std::string_view role) {
  return role == "system" || role == "user" || role == "assistant";
}

Mode ModeOf(std::span<const Message> messages) {
  return !messages.empty() && messages.back().role == "user" ? Mode::kPrompt
                                                             : Mode::kResponse;
}

std::string ConversationBlock(std::span<const Message> messages) {
  std::string out;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const Message& m = messages[i];
    if (!ValidRole(m.role))
      throw std::invalid_argument("unsupported message role \"" + m.role +
                                  "\" (use system, user or assistant)");
    if (i == 0) {
      if (m.role == "system" || m.role == "user")
        out += "USER: " + m.content;
      continue;
    }
    if (messages[i - 1].role == "system" && m.role == "user") {
      out += "\n\n" + m.content;
    } else if (m.role == "assistant") {
      out += "\n\nASSISTANT: " + m.content;
    } else if (m.role == "user") {
      out += "\n\nUSER: " + m.content;
    }
  }
  return out;
}

std::string Render(std::span<const Message> messages) {
  if (messages.empty())
    return {};
  const Mode mode = ModeOf(messages);
  std::string out(Head(mode));
  out += ConversationBlock(messages);
  out += Tail(mode);
  return out;
}

std::vector<std::int32_t> Tokenize(const Tokenizer& tok,
                                   std::span<const Message> messages) {
  if (messages.empty())
    return {};
  const Mode mode = ModeOf(messages);
  const std::string_view tail = Tail(mode);
  const std::size_t split = TailSplit(mode);
  std::string middle(HeadText(mode));
  middle += ConversationBlock(messages);
  middle += tail.substr(0, split);
  std::vector<std::int32_t> ids = tok.EncodeTemplate(kImStart);
  const std::vector<std::int32_t> body = tok.EncodeText(middle);
  ids.insert(ids.end(), body.begin(), body.end());
  const std::vector<std::int32_t> end = tok.EncodeTemplate(tail.substr(split));
  ids.insert(ids.end(), end.begin(), end.end());
  return ids;
}

std::vector<std::int32_t> PreambleIds(const Tokenizer& tok, Mode mode) {
  std::vector<std::int32_t> ids = tok.EncodeTemplate(kImStart);
  std::string middle(HeadText(mode));
  middle += "USER:";
  const std::vector<std::int32_t> body = tok.EncodeText(middle);
  ids.insert(ids.end(), body.begin(), body.end());
  return ids;
}

}  // namespace gufo::models::qwen3_guard::gen
