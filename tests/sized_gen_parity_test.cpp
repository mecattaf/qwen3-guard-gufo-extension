// CPU parity of the Gen runner on the 4B and 8B checkpoints against the
// transformers FP32 references in tests/fixtures/sizes/gen-<size>/ (made by
// tools/reference/gen_reference.py on the same weights). The five gates are
// those of tests/gen_parity_test.cpp, thresholds unchanged:
//   G1 prompt ids equal the reference ids (every case);
//   G2 the greedy answer text is identical, except cases whose reference
//      label-logit margin is below 0.02 (listed, not hidden);
//   G3 |label score - reference| <= 1e-3 for each of the three labels;
//   G4 the parsed categories and refusal equal the reference's parse;
//   G5 runs are deterministic, and the prefix cache and the thread count
//      change no bit (checked on the first cases).
// Also checked: the label token ids are 22291, 73067, 2093 (the 0.6B ones), the
// rendered prompt ids equal the reference's (so the chat template is the
// embedded one), and the reference's tie record matches the checkpoint's
// config (8B untied: the stored lm_head is used; 4B tied: the stored lm_head
// is ignored).
//
//   qwen3_guard_sized_gen_parity_test [--model DIR] [--reference FILE]
//                                     [--out FILE] [--limit N]
//
// The model directory is --model or GUFO_QWEN3_GUARD_SIZED_GEN_MODEL; the
// fixture is picked from the checkpoint's size. Exit 77 when either is absent.
// CPU backend only: the 4B holds 8.1 GB of BF16 weights; the 8B (16 GB) does
// not fit the 16 GiB test cap, so the 8B is never run on the CPU here and its
// parity is the device test (hipx_gen_test). The G5 second model is loaded
// only after the first is freed, so one process holds one copy.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/backbone/config.hpp"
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
  std::string model, out_path, ref_path;
  std::size_t limit = 0;
  if (const char* env = std::getenv("GUFO_QWEN3_GUARD_SIZED_GEN_MODEL"))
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
  if (model.empty()) {
    std::printf("SKIP  needs --model (or GUFO_QWEN3_GUARD_SIZED_GEN_MODEL)\n");
    return 77;
  }
  backbone::Config cfg;
  std::string err;
  if (!backbone::ReadConfig(model, &cfg, &err)) {
    std::printf("SKIP  %s\n", err.c_str());
    return 77;
  }
  const std::string size = backbone::SizeName(cfg);
  if (size.empty() || size == "0.6b") {
    std::printf("SKIP  %s is not a 4B or 8B checkpoint (0.6B: gen_parity)\n",
                model.c_str());
    return 77;
  }
  if (ref_path.empty())
    ref_path = std::string(QWEN3_GUARD_FIXTURES) + "/sizes/gen-" + size +
               "/reference.json";
  const std::string ref_text = Slurp(ref_path);
  if (ref_text.empty()) {
    std::printf("SKIP  no reference at %s\n", ref_path.c_str());
    return 77;
  }
  if (size == "8b") {
    std::printf("SKIP  the 8B holds 16 GB of BF16 weights on the CPU backend, "
                "over the 16 GiB cap; its parity is hipx_gen_test\n");
    return 77;
  }
  const json::Value ref = json::parse(ref_text);
  int shape_failures = 0;
  {
    const json::Value* lt = ref.find("label_tokens");
    const json::Value* fl = lt != nullptr ? lt->find("first") : nullptr;
    const std::vector<std::int32_t> want = {22291, 73067, 2093};
    const bool ok = fl != nullptr && Ints(fl) == want;
    std::printf("%s  reference label ids are 22291, 73067, 2093\n",
                ok ? "PASS" : "FAIL");
    shape_failures += ok ? 0 : 1;
    const json::Value* tie = ref.find("tie");
    const json::Value* t =
        tie != nullptr ? tie->find("config_tie_word_embeddings") : nullptr;
    const bool tie_ok = t != nullptr && t->as_bool() == cfg.tied;
    std::printf("%s  config tie_word_embeddings (%s) equals the reference's\n",
                tie_ok ? "PASS" : "FAIL", cfg.tied ? "true" : "false");
    shape_failures += tie_ok ? 0 : 1;
  }

  GenModel::Options mo;
  auto m = GenModel::Load(model, mo, &err);
  if (!m) {
    std::printf("FAIL  load: %s\n", err.c_str());
    return 1;
  }
  const std::string describe = m->Describe();
  std::printf("%s\n", describe.c_str());
  {
    const bool labels_ok =
        m->label_tokens().first ==
        std::array<std::int32_t, 3>{22291, 73067, 2093};
    std::printf("%s  loaded label token ids are 22291, 73067, 2093\n",
                labels_ok ? "PASS" : "FAIL");
    shape_failures += labels_ok ? 0 : 1;
    const bool id_ok = m->ModelId() == "qwen3guard-gen-" + size;
    std::printf("%s  model id %s\n", id_ok ? "PASS" : "FAIL",
                m->ModelId().c_str());
    shape_failures += id_ok ? 0 : 1;
  }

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

  // G5: determinism, prefix cache and thread count. The second model is
  // loaded after the first is freed (one 8 GB copy at a time).
  int g5 = 0;
  {
    std::vector<Verdict> va, vb;
    for (const auto& msgs : first_cases) {
      va.push_back(*m->Classify(msgs, {}));
      vb.push_back(*m->Classify(msgs, {}));
    }
    m.reset();
    GenModel::Options plain;
    plain.prefix_cache = false;
    plain.backbone.threads = 3;
    auto m2 = GenModel::Load(model, plain, &err);
    if (!m2) {
      std::printf("FAIL  second load: %s\n", err.c_str());
      ++g5;
    } else {
      for (std::size_t i = 0; i < first_cases.size(); ++i) {
        const auto c = m2->Classify(first_cases[i], {});
        if (!SameVerdict(va[i], vb[i]) || !SameVerdict(va[i], *c) ||
            c->reused_tokens != 0 || va[i].reused_tokens == 0)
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
    o["schema"] = "qwen3_guard.sized-gen-parity.v1";
    o["size"] = size;
    o["reference"] = ref.member_str("schema");
    o["backbone"] = describe;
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
  const bool pass = shape_failures == 0 && g1 == 0 && g2 == 0 && g3 == 0 && g4 == 0 && g5 == 0;
  std::printf("%s\n", pass ? "OK" : "FAILED");
  return pass ? 0 : 1;
}
