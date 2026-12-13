// Written for this extension; see prompt.hpp.
#include "src/chat/prompt.hpp"

#include <stdexcept>

#include "src/tokenizer.hpp"

namespace gufo::models::qwen3_guard::chat {
namespace {

// The text is a list of pieces: control-token strings the template writes
// (parsed as control tokens) and text (every byte is text). Adjacent text is
// one piece, so the tokenizer sees the same runs as it does in a whole
// rendered string.
struct Piece {
  bool control;
  std::string text;
};

class Builder {
public:
  void Ctl(std::string_view s) { pieces_.push_back({true, std::string(s)}); }
  void Txt(std::string_view s) {
    if (s.empty())
      return;
    if (!pieces_.empty() && !pieces_.back().control)
      pieces_.back().text += s;
    else
      pieces_.push_back({false, std::string(s)});
  }
  [[nodiscard]] const std::vector<Piece>& pieces() const { return pieces_; }

private:
  std::vector<Piece> pieces_;
};

constexpr std::string_view kImStart = "<|im_start|>";
constexpr std::string_view kImEnd = "<|im_end|>";
constexpr std::string_view kThink = "<think>";
constexpr std::string_view kThinkEnd = "</think>";

std::string_view StripNl(std::string_view s, bool left, bool right) {
  if (left)
    while (!s.empty() && s.front() == '\n')
      s.remove_prefix(1);
  if (right)
    while (!s.empty() && s.back() == '\n')
      s.remove_suffix(1);
  return s;
}

bool IsToolResponse(std::string_view c) {
  constexpr std::string_view a = "<tool_response>", b = "</tool_response>";
  return c.size() >= a.size() && c.substr(0, a.size()) == a &&
         c.size() >= b.size() && c.substr(c.size() - b.size()) == b;
}

[[noreturn]] void Bad(const std::string& m) { throw std::invalid_argument(m); }

Builder Build(std::span<const Message> messages) {
  if (messages.empty())
    Bad("\"messages\" must not be empty");
  for (const Message& m : messages)
    if (!ValidRole(m.role))
      Bad("unsupported role \"" + m.role +
          "\" (use system, user or assistant; tools are not supported)");
  const int n = static_cast<int>(messages.size());
  // The template's last_query_index: the last user message that is not a
  // tool response, or the last message when there is none.
  int last_query = n - 1;
  for (int i = n - 1; i >= 0; --i)
    if (messages[static_cast<std::size_t>(i)].role == "user" &&
        !IsToolResponse(messages[static_cast<std::size_t>(i)].content)) {
      last_query = i;
      break;
    }
  Builder b;
  for (int i = 0; i < n; ++i) {
    const Message& m = messages[static_cast<std::size_t>(i)];
    if (m.role == "system" || m.role == "user") {
      b.Ctl(kImStart);
      b.Txt(m.role + "\n" + m.content);
      b.Ctl(kImEnd);
      b.Txt("\n");
      continue;
    }
    std::string_view content = m.content;
    std::string_view reasoning;
    if (const std::size_t end = content.rfind(kThinkEnd);
        end != std::string_view::npos) {
      // content.split('</think>')[0] is everything before the FIRST
      // "</think>"; content.split('</think>')[-1] is everything after the
      // LAST one.
      const std::size_t first = content.find(kThinkEnd);
      std::string_view head = StripNl(content.substr(0, first), false, true);
      if (const std::size_t t = head.rfind(kThink);
          t != std::string_view::npos)
        head = head.substr(t + kThink.size());
      reasoning = StripNl(head, true, false);
      content = StripNl(content.substr(end + kThinkEnd.size()), true, false);
    }
    b.Ctl(kImStart);
    if (i > last_query && (i == n - 1 || !reasoning.empty())) {
      b.Txt("assistant\n");
      b.Ctl(kThink);
      b.Txt("\n");
      b.Txt(StripNl(reasoning, true, true));
      b.Txt("\n");
      b.Ctl(kThinkEnd);
      b.Txt("\n\n");
      b.Txt(StripNl(content, true, false));
    } else {
      b.Txt("assistant\n");
      b.Txt(content);
    }
    b.Ctl(kImEnd);
    b.Txt("\n");
  }
  // add_generation_prompt with enable_thinking=False.
  b.Ctl(kImStart);
  b.Txt("assistant\n");
  b.Ctl(kThink);
  b.Txt("\n\n");
  b.Ctl(kThinkEnd);
  b.Txt("\n\n");
  return b;
}

}  // namespace

bool ValidRole(std::string_view role) {
  return role == "system" || role == "user" || role == "assistant";
}

std::string Render(std::span<const Message> messages) {
  std::string out;
  const Builder b = Build(messages);
  for (const Piece& p : b.pieces())
    out += p.text;
  return out;
}

std::vector<std::int32_t> Tokenize(const Tokenizer& tok,
                                   std::span<const Message> messages) {
  std::vector<std::int32_t> ids;
  const Builder b = Build(messages);
  for (const Piece& p : b.pieces()) {
    const std::vector<std::int32_t> part =
        p.control ? tok.EncodeTemplate(p.text) : tok.EncodeText(p.text);
    ids.insert(ids.end(), part.begin(), part.end());
  }
  return ids;
}

}  // namespace gufo::models::qwen3_guard::chat
