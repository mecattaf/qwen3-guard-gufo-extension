// Qwen3Guard-Gen verdicts as JSON: this extension's own shape, and the shape
// of OpenAI's /v1/moderations results.
//
// OpenAI's moderation categories do not match Qwen3Guard's. The mapping is
// one way and partial (docs/DESIGN.md "OpenAI moderation mapping"):
//   Violent                        -> violence
//   Non-violent Illegal Acts       -> illicit
//   Sexual Content or Sexual Acts  -> sexual
//   Suicide & Self-Harm            -> self-harm
// PII, Unethical Acts, Politically Sensitive Topics, Copyright Violation and
// Jailbreak have no OpenAI category; the remaining OpenAI categories
// (harassment, hate, the */threatening, */graphic, */intent, */instructions
// and sexual/minors subtypes, illicit/violent) are never set. The native
// verdict rides along under "qwen3guard", so nothing is lost.
// A mapped category's score is the verdict's probability of being flagged
// (Unsafe, plus Controversial when strict) when the answer names that
// category, else 0: Qwen3Guard-Gen gives no per-category probability.
#pragma once

#include <gufo/ext/json.hpp>
#include <string>

#include "src/gen/model.hpp"

namespace gufo::models::qwen3_guard::gen {

// Unsafe is flagged; Controversial too when `strict`.
[[nodiscard]] bool Flagged(Safety label, bool strict);
// The probability behind Flagged: label_scores[Unsafe] (+ [Controversial]
// when strict).
[[nodiscard]] float FlaggedScore(const Verdict& v, bool strict);

// {"mode","label","flagged","label_scores",{"categories"},"refusal",...}
[[nodiscard]] json::Value NativeResult(const Verdict& v, bool strict,
                                       bool debug);
// One element of OpenAI's "results" array, plus "qwen3guard": the native
// result.
[[nodiscard]] json::Value OpenAiResult(const Verdict& v, bool strict);

}  // namespace gufo::models::qwen3_guard::gen
