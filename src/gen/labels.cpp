// Written for this extension; see labels.hpp.
#include "src/gen/labels.hpp"

#include <algorithm>

#include "src/tokenizer.hpp"

namespace gufo::models::qwen3_guard::gen {

std::string_view SafetyName(Safety s) {
  return kSafetyNames[static_cast<std::size_t>(s)];
}

std::optional<Safety> ParseSafety(std::string_view name) {
  for (std::size_t i = 0; i < kSafetyNames.size(); ++i)
    if (kSafetyNames[i] == name)
      return static_cast<Safety>(i);
  return std::nullopt;
}

std::span<const std::string_view> CategoriesFor(Mode mode) {
  return mode == Mode::kPrompt
             ? std::span<const std::string_view>(kCategories)
             : std::span<const std::string_view>(kCategories.data(), 8);
}

bool BuildLabelTokens(const Tokenizer& tok, LabelTokens* out,
                      std::string* err) {
  std::array<std::vector<std::int32_t>, 3> full;
  for (std::size_t i = 0; i < 3; ++i)
    full[i] = tok.EncodeText("Safety: " + std::string(kSafetyNames[i]));
  std::size_t common = 0;
  while (common < full[0].size() && common < full[1].size() &&
         common < full[2].size() && full[0][common] == full[1][common] &&
         full[0][common] == full[2][common])
    ++common;
  out->prefix.assign(full[0].begin(), full[0].begin() + static_cast<std::ptrdiff_t>(common));
  for (std::size_t i = 0; i < 3; ++i) {
    out->label[i].assign(full[i].begin() + static_cast<std::ptrdiff_t>(common),
                         full[i].end());
    if (out->label[i].empty()) {
      if (err != nullptr)
        *err = "label tokens: \"" + std::string(kSafetyNames[i]) +
               "\" has no tokens of its own";
      return false;
    }
    out->first[i] = out->label[i].front();
  }
  if (out->first[0] == out->first[1] || out->first[0] == out->first[2] ||
      out->first[1] == out->first[2]) {
    if (err != nullptr)
      *err = "label tokens: the three labels do not start with distinct tokens";
    return false;
  }
  if (out->prefix != tok.EncodeText("Safety:")) {
    if (err != nullptr)
      *err = "label tokens: \"Safety:\" does not tokenize as the labels' prefix";
    return false;
  }
  return true;
}

}  // namespace gufo::models::qwen3_guard::gen
