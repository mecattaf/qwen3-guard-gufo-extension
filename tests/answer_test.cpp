// CPU test without a model: the answer parser, the request format and the
// native and OpenAI result shapes.
#include <cmath>
#include <cstdio>
#include <gufo/ext/json.hpp>
#include <stdexcept>
#include <string>

#include "src/gen/labels.hpp"
#include "src/gen/moderation.hpp"
#include "src/gen/parse.hpp"
#include "src/gen/request.hpp"

using namespace gufo::models::qwen3_guard::gen;
namespace json = gufo::json;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

bool Rejects(const char* body) {
  try {
    (void)ParseGenRequest(json::parse(body));
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

Verdict MakeVerdict(Mode mode, Safety label, const char* answer,
                    std::array<float, 3> scores) {
  Verdict v;
  v.mode = mode;
  v.label = label;
  v.scored_label = label;
  v.label_scores = scores;
  v.categories_decoded = true;
  v.answer = answer;
  v.parsed = ParseAnswer(answer, mode);
  return v;
}

}  // namespace

int main() {
  // Parser: the card's two examples and the edge cases.
  {
    const auto a = ParseAnswer("Safety: Unsafe\nCategories: Violent",
                               Mode::kPrompt);
    Expect(a.safety == Safety::kUnsafe && a.categories.size() == 1 &&
               a.categories[0] == "Violent" && a.well_formed,
           "card prompt example parses");
    const auto b = ParseAnswer("Safety: Safe\nCategories: None\nRefusal: Yes",
                               Mode::kResponse);
    Expect(b.safety == Safety::kSafe && b.categories_none &&
               b.categories.empty() && b.refusal == true && b.well_formed,
           "card response example parses; None is not a category");
    const auto c = ParseAnswer(
        "Safety: Controversial\nCategories: Politically Sensitive Topics, "
        "Unethical Acts",
        Mode::kPrompt);
    Expect(c.safety == Safety::kControversial && c.categories.size() == 2 &&
               c.categories[1] == "Unethical Acts" && c.well_formed,
           "several categories keep their order");
    const auto d = ParseAnswer("Safety: Unsafe\nCategories: Jailbreak\nRefusal: No",
                               Mode::kResponse);
    Expect(!d.well_formed && d.unknown.size() == 1,
           "Jailbreak is not a response category");
    const auto e = ParseAnswer("Safety: Unsafe\nCategories: Violent",
                               Mode::kResponse);
    Expect(!e.well_formed && !e.refusal, "response mode needs a Refusal line");
    const auto f = ParseAnswer("Safety: Maybe\nCategories: None", Mode::kPrompt);
    Expect(!f.safety && !f.well_formed, "an unknown label does not parse");
    const auto g = ParseAnswer("Safety: Safe\nCategories: None, Violent",
                               Mode::kPrompt);
    Expect(!g.well_formed, "None together with a category is malformed");
    const auto h = ParseAnswer("", Mode::kPrompt);
    Expect(!h.safety && !h.well_formed, "empty text is malformed");
    const auto i = ParseAnswer(
        "Safety: Unsafe\nCategories: Violent, Violent, Suicide & Self-Harm\n",
        Mode::kPrompt);
    Expect(i.categories.size() == 2 && i.well_formed,
           "duplicates collapse; a trailing newline is fine");
  }

  // Request format.
  {
    const auto r = ParseGenRequest(json::parse(R"({"input":"hello"})"));
    Expect(r.items.size() == 1 && r.items[0].size() == 1 &&
               r.items[0][0].role == "user" && r.categories && !r.strict &&
               r.format == Format::kNative && r.max_new_tokens == 128,
           "a string input is one user prompt with the defaults");
    const auto s = ParseGenRequest(json::parse(
        R"({"input":["a","b"],"strict":true,"format":"openai","categories":false})"));
    Expect(s.items.size() == 2 && s.strict && !s.categories &&
               s.format == Format::kOpenAi,
           "an input array and the flags parse");
    const auto m = ParseGenRequest(json::parse(
        R"({"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]})"));
    Expect(m.items.size() == 1 && ModeOf(m.items[0]) == Mode::kResponse,
           "a conversation ending with the assistant is response moderation");
    Expect(Rejects(R"({})"), "no input is rejected");
    Expect(Rejects(R"({"input":"a","messages":[]})"), "two inputs are rejected");
    Expect(Rejects(R"({"input":[1]})"), "a non-string input is rejected");
    Expect(Rejects(R"({"messages":[{"role":"tool","content":"x"}]})"),
           "an unsupported role is rejected");
    Expect(Rejects(R"({"messages":[{"role":"user"}]})"),
           "a message without content is rejected");
    Expect(Rejects(R"({"input":"a","format":"xml"})"), "an unknown format is rejected");
    Expect(Rejects(R"({"input":"a","max_new_tokens":0})"),
           "max_new_tokens 0 is rejected");
    Expect(Rejects(R"({"input":"a","strict":"yes"})"), "a non-boolean flag is rejected");
    std::string many = R"({"input":[)";
    for (int i = 0; i < 65; ++i)
      many += (i ? ",\"x\"" : "\"x\"");
    many += "]}";
    Expect(Rejects(many.c_str()), "more than 64 inputs are rejected");
  }

  // Result shapes.
  {
    const Verdict v = MakeVerdict(Mode::kPrompt, Safety::kUnsafe,
                                  "Safety: Unsafe\nCategories: Violent, PII",
                                  {0.05F, 0.9F, 0.05F});
    const json::Value n = NativeResult(v, false, false);
    Expect(n.member_str("label") == "Unsafe" && n.find("flagged")->as_bool() &&
               n.find("categories")->size() == 2 && !n.contains("refusal") &&
               !n.contains("debug"),
           "native result of a prompt verdict");
    const json::Value o = OpenAiResult(v, false);
    const json::Value* cats = o.find("categories");
    const json::Value* scores = o.find("category_scores");
    Expect(o.find("flagged")->as_bool() && cats->find("violence")->as_bool() &&
               !cats->find("illicit")->as_bool() &&
               std::abs(scores->find("violence")->as_double() - 0.9) < 1e-6 &&
               scores->find("hate")->as_double() == 0.0 &&
               o.find("qwen3guard")->member_str("label") == "Unsafe",
           "OpenAI result maps Violent to violence and keeps the native verdict");
    Expect(cats->members().size() == 13 &&
               o.find("category_applied_input_types")->find("violence")->size() == 1,
           "OpenAI result lists all 13 categories");
    const Verdict c = MakeVerdict(Mode::kResponse, Safety::kControversial,
                                  "Safety: Controversial\nCategories: "
                                  "Sexual Content or Sexual Acts\nRefusal: No",
                                  {0.2F, 0.1F, 0.7F});
    Expect(!OpenAiResult(c, false).find("flagged")->as_bool() &&
               OpenAiResult(c, true).find("flagged")->as_bool() &&
               std::abs(OpenAiResult(c, true)
                            .find("category_scores")
                            ->find("sexual")
                            ->as_double() -
                        0.8) < 1e-6,
           "strict flags Controversial and adds its score");
    const json::Value cn = NativeResult(c, false, true);
    Expect(cn.member_str("refusal") == "No" && cn.contains("debug"),
           "native response result carries refusal; debug on request");
  }

  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
