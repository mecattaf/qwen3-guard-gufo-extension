// CPU parity of the Gen runner against the transformers FP32 reference
// (tests/fixtures/gen/reference.json, made by tools/reference/gen_reference.py
// on the same weights). Needs the model:
//
//   qwen3_guard_gen_parity_test --model DIR [--reference FILE] [--out FILE]
//                               [--limit N]
//
// or GUFO_QWEN3_GUARD_GEN_MODEL (test code only). Skips with 77 without a
// model or a reference. The gates are docs/QUALITY.md "Gates", written before
// the first run:
//   G1 prompt ids equal the reference ids (every case);
//   G2 the greedy answer text is identical, except cases whose reference
//      label-logit margin is below 0.02 (listed, not hidden);
//   G3 |label score - reference| <= 1e-3 for each of the three labels;
//   G4 the parsed categories and refusal equal the reference's parse;
//   G5 runs are deterministic, and the prefix cache and the thread count
//      change no bit (checked on the first cases).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/gen/model.hpp"
#include "src/gen/parse.hpp"
#include "src/gen/prompt.hpp"
#include "src/tokenizer.hpp"

using namespace gufo::models::qwen3_guard;
using namespace gufo::models::qwen3_guard::gen;
namespace json = gufo::json;

namespace {

std::string Slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<std::int32_t> Ints(const json::Value* v) {
  std::vector<std::int32_t> out;
  if (v != nullptr)
    for (const auto& x : v->items())
      out.push_back(static_cast<std::int32_t>(x.as_double()));
  return out;
}

bool SameVerdict(const Verdict& a, const Verdict& b) {
  return a.label_logits == b.label_logits && a.label_scores == b.label_scores &&
         a.answer_ids == b.answer_ids && a.label_mass == b.label_mass;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, out_path;
  std::string ref_path =
      std::string(QWEN3_GUARD_FIXTURES) + "/gen/reference.json";
  std::size_t limit = 0;
  if (const char* env = std::getenv("GUFO_QWEN3_GUARD_GEN_MODEL"))
    model = env;
  for (int i = 1; i + 1 < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model")
      model = argv[++i];
    else if (a == "--reference")
      ref_path = argv[++i];
    else if (a == "--out")
      out_path = argv[++i];
    else if (a == "--limit")
      limit = static_cast<std::size_t>(std::atoi(argv[++i]));
  }
  const std::string ref_text = Slurp(ref_path);
  if (model.empty() || ref_text.empty()) {
    std::printf("SKIP  needs --model (or GUFO_QWEN3_GUARD_GEN_MODEL) and %s\n",
                ref_path.c_str());
    return 77;
  }
  const json::Value ref = json::parse(ref_text);

  GenModel::Options mo;
  std::string err;
  auto m = GenModel::Load(model, mo, &err);
  if (!m) {
    std::printf("FAIL  load: %s\n", err.c_str());
    return 1;
  }
  std::printf("%s\n", m->Describe().c_str());

  int g1 = 0, g2 = 0, g2_excused = 0, g3 = 0, g4 = 0, n = 0;
  double worst_score = 0, worst_logit = 0;
  json::Value rows = json::Value::array();
  std::vector<std::vector<Message>> first_cases;
  for (const auto& c : ref.find("cases")->items()) {
    if (limit != 0 && static_cast<std::size_t>(n) >= limit)
      break;
    std::vector<Message> msgs;
    for (const auto& mm : c.find("messages")->items())
      msgs.push_back({mm.member_str("role"), mm.member_str("content")});
    if (first_cases.size() < 3)
      first_cases.push_back(msgs);
    const std::string id = c.member_str("id");
    ++n;
    const auto ids = Tokenize(m->tokenizer(), msgs);
    const bool ids_ok = ids == Ints(c.find("ids"));
    ClassifyOptions co;
    const auto v = m->Classify(msgs, co);
    const json::Value* rl = c.find("label_logits");
    const json::Value* rs = c.find("label_scores");
    double ds = 0, dl = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      const std::string k(kSafetyNames[i]);
      ds = std::max(ds, std::fabs(v->label_scores[i] - rs->member_double(k)));
      dl = std::max(dl, std::fabs(v->label_logits[i] - rl->member_double(k)));
    }
    worst_score = std::max(worst_score, ds);
    worst_logit = std::max(worst_logit, dl);
    const double margin = c.member_double("margin");
    const bool text_ok = v->answer == c.member_str("greedy_text");
    const ParsedAnswer pr = ParseAnswer(c.member_str("greedy_text"), v->mode);
    const bool parse_ok = pr.categories == v->parsed.categories &&
                          pr.categories_none == v->parsed.categories_none &&
                          pr.refusal == v->parsed.refusal &&
                          pr.safety == v->parsed.safety;
    if (!ids_ok)
      ++g1;
    if (!text_ok) {
      if (margin < 0.02)
        ++g2_excused;
      else
        ++g2;
    }
    if (ds > 1e-3)
      ++g3;
    if (!parse_ok && margin >= 0.02)
      ++g4;
    if (!ids_ok || !text_ok || ds > 1e-3 || !parse_ok)
      std::printf("DIFF  %-28s ids %s text %s dscore %.2e dlogit %.2e margin %.3f\n"
                  "      ours: %s\n      ref:  %s\n",
                  id.c_str(), ids_ok ? "ok" : "DIFF", text_ok ? "ok" : "DIFF", ds,
                  dl, margin, v->answer.c_str(),
                  c.member_str("greedy_text").c_str());
    json::Value r = json::Value::object();
    r["id"] = id;
    r["ids_equal"] = ids_ok;
    r["text_equal"] = text_ok;
    r["parse_equal"] = parse_ok;
    r["max_abs_score_diff"] = ds;
    r["max_abs_logit_diff"] = dl;
    r["margin"] = margin;
    r["label"] = std::string(SafetyName(v->label));
    r["prompt_tokens"] = v->prompt_tokens;
    r["reused_tokens"] = v->reused_tokens;
    r["greedy_agrees"] = v->greedy_agrees;
    rows.push_back(std::move(r));
  }

  // G5: determinism, prefix cache and thread count.
  int g5 = 0;
  {
    GenModel::Options plain;
    plain.prefix_cache = false;
    plain.backbone.threads = 3;
    auto m2 = GenModel::Load(model, plain, &err);
    if (!m2) {
      std::printf("FAIL  second load: %s\n", err.c_str());
      ++g5;
    } else {
      for (const auto& msgs : first_cases) {
        const auto a = m->Classify(msgs, {});
        const auto b = m->Classify(msgs, {});
        const auto c = m2->Classify(msgs, {});
        if (!SameVerdict(*a, *b) || !SameVerdict(*a, *c) ||
            c->reused_tokens != 0 || a->reused_tokens == 0)
          ++g5;
      }
    }
  }

  std::printf(
      "cases %d | G1 id mismatches %d | G2 text mismatches %d (+%d with "
      "margin < 0.02) | G3 score diffs > 1e-3: %d (worst %.2e; worst logit "
      "diff %.2e) | G4 parse mismatches %d | G5 exactness failures %d\n",
      n, g1, g2, g2_excused, g3, worst_score, worst_logit, g4, g5);
  if (!out_path.empty()) {
    json::Value o = json::Value::object();
    o["schema"] = "qwen3_guard.gen-parity.v1";
    o["reference"] = ref.member_str("schema");
    o["backbone"] = m->Describe();
    o["cases"] = n;
    o["g1_id_mismatches"] = g1;
    o["g2_text_mismatches"] = g2;
    o["g2_excused_low_margin"] = g2_excused;
    o["g3_score_diffs_over_1e-3"] = g3;
    o["g4_parse_mismatches"] = g4;
    o["g5_exactness_failures"] = g5;
    o["worst_abs_score_diff"] = worst_score;
    o["worst_abs_logit_diff"] = worst_logit;
    o["rows"] = std::move(rows);
    std::ofstream(out_path) << o.dump() << "\n";
  }
  const bool pass = g1 == 0 && g2 == 0 && g3 == 0 && g4 == 0 && g5 == 0;
  std::printf("%s\n", pass ? "OK" : "FAILED");
  return pass ? 0 : 1;
}
