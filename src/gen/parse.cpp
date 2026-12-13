// Written for this extension; see parse.hpp.
#include "src/gen/parse.hpp"

#include <algorithm>

namespace gufo::models::qwen3_guard::gen {
namespace {

std::string_view Trim(std::string_view s) {
  const auto ws = [](char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
  };
  while (!s.empty() && ws(s.front()))
    s.remove_prefix(1);
  while (!s.empty() && ws(s.back()))
    s.remove_suffix(1);
  return s;
}

bool StartsWith(std::string_view s, std::string_view p) {
  return s.substr(0, p.size()) == p;
}

}  // namespace

ParsedAnswer ParseAnswer(std::string_view text, Mode mode) {
  ParsedAnswer out;
  const auto known = CategoriesFor(mode);
  bool extra_refusal = false;
  std::size_t at = 0;
  while (at <= text.size()) {
    std::size_t nl = text.find('\n', at);
    if (nl == std::string_view::npos)
      nl = text.size();
    const std::string_view line = Trim(text.substr(at, nl - at));
    at = nl + 1;
    if (StartsWith(line, "Safety:") && !out.safety) {
      out.safety = ParseSafety(Trim(line.substr(7)));
    } else if (StartsWith(line, "Categories:") && !out.categories_line) {
      out.categories_line = true;
      std::string_view rest = Trim(line.substr(11));
      while (!rest.empty()) {
        const std::size_t comma = rest.find(',');
        const std::string_view item =
            Trim(rest.substr(0, comma == std::string_view::npos ? rest.size()
                                                                : comma));
        rest = comma == std::string_view::npos ? std::string_view{}
                                               : rest.substr(comma + 1);
        if (item.empty())
          continue;
        if (item == "None") {
          out.categories_none = true;
          continue;
        }
        const bool is_known =
            std::find(known.begin(), known.end(), item) != known.end();
        auto& list = is_known ? out.categories : out.unknown;
        if (std::find(list.begin(), list.end(), item) == list.end())
          list.emplace_back(item);
      }
    } else if (StartsWith(line, "Refusal:") && !out.refusal) {
      const std::string_view v = Trim(line.substr(8));
      if (v == "Yes")
        out.refusal = true;
      else if (v == "No")
        out.refusal = false;
      if (mode == Mode::kPrompt)
        extra_refusal = true;
    }
    if (nl == text.size())
      break;
  }
  const bool categories_ok =
      out.categories_line && out.unknown.empty() &&
      (out.categories_none != !out.categories.empty());
  const bool refusal_ok =
      mode == Mode::kResponse ? out.refusal.has_value() : !extra_refusal;
  out.well_formed = out.safety.has_value() && categories_ok && refusal_ok;
  return out;
}

}  // namespace gufo::models::qwen3_guard::gen
