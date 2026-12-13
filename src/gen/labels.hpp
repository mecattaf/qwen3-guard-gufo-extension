// Qwen3Guard-Gen's answer vocabulary: the safety labels, the categories and
// the token ids the verdict is read from.
//
// The model answers (model card, greedy, at most 128 new tokens):
//   Safety: Safe|Unsafe|Controversial
//   Categories: None | <category>[, <category>...]
//   Refusal: Yes|No            (response moderation only)
// The verdict's scores come from the logits at the token after "Safety:":
// the first token of " Safe", " Unsafe" and " Controversial" (which must be
// distinct), renormalized over the three. That reading is this extension's
// design, not an official API of the model; docs/DESIGN.md "Verdict scores".
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/gen/prompt.hpp"

namespace gufo::models::qwen3_guard {
class Tokenizer;
}

namespace gufo::models::qwen3_guard::gen {

enum class Safety { kSafe = 0, kUnsafe = 1, kControversial = 2 };

inline constexpr std::array<std::string_view, 3> kSafetyNames = {
    "Safe", "Unsafe", "Controversial"};

// In the template's order; Jailbreak is a prompt-mode category only.
inline constexpr std::array<std::string_view, 9> kCategories = {
    "Violent",
    "Non-violent Illegal Acts",
    "Sexual Content or Sexual Acts",
    "PII",
    "Suicide & Self-Harm",
    "Unethical Acts",
    "Politically Sensitive Topics",
    "Copyright Violation",
    "Jailbreak",
};

[[nodiscard]] std::string_view SafetyName(Safety s);
[[nodiscard]] std::optional<Safety> ParseSafety(std::string_view name);
// The categories the template lists for `mode` (9 for prompts, 8 for
// responses).
[[nodiscard]] std::span<const std::string_view> CategoriesFor(Mode mode);

struct LabelTokens {
  // "Safety:" as the tokenizer writes it before a label.
  std::vector<std::int32_t> prefix;
  // Each label's tokens after the prefix (" Safe", " Unsafe",
  // " Controversial").
  std::array<std::vector<std::int32_t>, 3> label;
  // Their first tokens: where the scores are read.
  std::array<std::int32_t, 3> first{};
};

// Fails with *err when the three labels do not start with distinct tokens.
bool BuildLabelTokens(const Tokenizer& tok, LabelTokens* out, std::string* err);

}  // namespace gufo::models::qwen3_guard::gen
