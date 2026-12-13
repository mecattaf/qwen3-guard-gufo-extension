// Written for this extension; see moderation.hpp. The OpenAI field names
// follow the public /v1/moderations reference (results[].flagged,
// categories, category_scores, category_applied_input_types).
#include "src/gen/moderation.hpp"

#include <array>
#include <string_view>
#include <utility>

namespace gufo::models::qwen3_guard::gen {
namespace {

constexpr std::array<std::string_view, 13> kOpenAiCategories = {
    "harassment",
    "harassment/threatening",
    "hate",
    "hate/threatening",
    "illicit",
    "illicit/violent",
    "self-harm",
    "self-harm/intent",
    "self-harm/instructions",
    "sexual",
    "sexual/minors",
    "violence",
    "violence/graphic",
};

constexpr std::array<std::pair<std::string_view, std::string_view>, 4>
    kToOpenAi = {{
        {"Violent", "violence"},
        {"Non-violent Illegal Acts", "illicit"},
        {"Sexual Content or Sexual Acts", "sexual"},
        {"Suicide & Self-Harm", "self-harm"},
    }};

bool Named(const Verdict& v, std::string_view openai) {
  for (const auto& [qwen, oa] : kToOpenAi) {
    if (oa != openai)
      continue;
    for (const auto& c : v.parsed.categories)
      if (c == qwen)
        return true;
  }
  return false;
}

double Round6(float x) {
  return static_cast<double>(static_cast<long long>(
             static_cast<double>(x) * 1e6 + (x >= 0 ? 0.5 : -0.5))) /
         1e6;
}

}  // namespace

bool Flagged(Safety label, bool strict) {
  return label == Safety::kUnsafe ||
         (strict && label == Safety::kControversial);
}

float FlaggedScore(const Verdict& v, bool strict) {
  float s = v.label_scores[static_cast<std::size_t>(Safety::kUnsafe)];
  if (strict)
    s += v.label_scores[static_cast<std::size_t>(Safety::kControversial)];
  return s;
}

json::Value NativeResult(const Verdict& v, bool strict, bool debug) {
  json::Value r = json::Value::object();
  r["mode"] = std::string(ModeName(v.mode));
  r["label"] = std::string(SafetyName(v.label));
  r["flagged"] = Flagged(v.label, strict);
  json::Value scores = json::Value::object();
  for (std::size_t i = 0; i < 3; ++i)
    scores[std::string(kSafetyNames[i])] = Round6(v.label_scores[i]);
  r["label_scores"] = std::move(scores);
  if (v.categories_decoded) {
    json::Value cats = json::Value::array();
    for (const auto& c : v.parsed.categories)
      cats.push_back(c);
    r["categories"] = std::move(cats);
    if (v.mode == Mode::kResponse)
      r["refusal"] = v.parsed.refusal
                         ? json::Value(std::string(*v.parsed.refusal ? "Yes"
                                                                     : "No"))
                         : json::Value(nullptr);
    r["answer"] = v.answer;
    r["well_formed"] = v.parsed.well_formed;
    if (!v.parsed.unknown.empty()) {
      json::Value unk = json::Value::array();
      for (const auto& c : v.parsed.unknown)
        unk.push_back(c);
      r["unknown_categories"] = std::move(unk);
    }
  }
  if (debug) {
    json::Value d = json::Value::object();
    d["scored_label"] = std::string(SafetyName(v.scored_label));
    json::Value logits = json::Value::object();
    for (std::size_t i = 0; i < 3; ++i)
      logits[std::string(kSafetyNames[i])] =
          static_cast<double>(v.label_logits[i]);
    d["label_logits"] = std::move(logits);
    d["label_mass"] = static_cast<double>(v.label_mass);
    d["greedy_agrees"] = v.greedy_agrees;
    d["prompt_tokens"] = v.prompt_tokens;
    d["reused_tokens"] = v.reused_tokens;
    json::Value ids = json::Value::array();
    for (const auto id : v.answer_ids)
      ids.push_back(static_cast<int>(id));
    d["answer_ids"] = std::move(ids);
    r["debug"] = std::move(d);
  }
  return r;
}

json::Value OpenAiResult(const Verdict& v, bool strict) {
  const bool flagged = Flagged(v.label, strict);
  const float score = FlaggedScore(v, strict);
  json::Value r = json::Value::object();
  r["flagged"] = flagged;
  json::Value cats = json::Value::object();
  json::Value scores = json::Value::object();
  json::Value applied = json::Value::object();
  for (const std::string_view name : kOpenAiCategories) {
    const bool named = Named(v, name);
    cats[std::string(name)] = flagged && named;
    scores[std::string(name)] = named ? Round6(score) : 0.0;
    json::Value types = json::Value::array();
    if (named)
      types.push_back("text");
    applied[std::string(name)] = std::move(types);
  }
  r["categories"] = std::move(cats);
  r["category_scores"] = std::move(scores);
  r["category_applied_input_types"] = std::move(applied);
  r["qwen3guard"] = NativeResult(v, strict, false);
  return r;
}

}  // namespace gufo::models::qwen3_guard::gen
