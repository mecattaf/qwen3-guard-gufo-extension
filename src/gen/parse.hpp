// Parser of Qwen3Guard-Gen's answer text.
//
// The model card parses with regular expressions over the whole text
// (`Safety: (Safe|Unsafe|Controversial)`, `Refusal: (Yes|No)` and a findall
// over the category names), which also returns "None" as a category. This
// parser reads the same three lines but strictly: it keeps "None" apart,
// reports any category it does not know, and says whether the answer had the
// shape the template asks for.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/gen/labels.hpp"
#include "src/gen/prompt.hpp"

namespace gufo::models::qwen3_guard::gen {

struct ParsedAnswer {
  std::optional<Safety> safety;
  bool categories_line{false};
  bool categories_none{false};
  // Known categories, in the answer's order, without duplicates.
  std::vector<std::string> categories;
  // Entries of the Categories line that are not a known category for the mode.
  std::vector<std::string> unknown;
  std::optional<bool> refusal;  // "Refusal: Yes" -> true
  // Safety line present; Categories line present with "None" or known
  // categories only (not both); a Refusal line in response mode and none in
  // prompt mode.
  bool well_formed{false};
};

[[nodiscard]] ParsedAnswer ParseAnswer(std::string_view text, Mode mode);

}  // namespace gufo::models::qwen3_guard::gen
