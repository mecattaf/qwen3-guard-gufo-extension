// Device test of Qwen3Guard-Gen-4B / -8B through the sized hip backend
// (Backend::kHip, hipx). GPU lane only: written and compiled, never run
// before the hardware round. Skips with 77 without the model
// (--model DIR or GUFO_QWEN3_GUARD_SIZED_GEN_MODEL), the fixture, or a gfx1151
// device.
//
//   qwen3_guard_hipx_gen_test [--model DIR] [--reference FILE] [--out FILE]
//                             [--limit N]
//
// All conversations of tests/fixtures/sizes/gen-<size>/reference.json (48 by
// default), run as one request would be, in batches of up to 32. The five
// gates of tests/gen_parity_test.cpp, thresholds unchanged:
//   G1 prompt ids equal the reference ids;
//   G2 the greedy answer text is identical, except cases whose reference
//      label-logit margin is below 0.02 (listed);
//   G3 |label score - reference| <= 1e-3 for each of the three labels;
//   G4 the parsed categories and refusal equal the reference's parse;
//   G5 exactness on the device: a repeat gives the same bits, and a case run
//      alone equals the same case inside the batch (the prefix cache does not
//      exist on this path; thread count does not apply).
// The device computes with BF16-rounded GEMM inputs, so G3 at 1e-3 may be
// tighter than the hardware can meet. It is reported as measured, not
// relaxed here: the provisional device tolerances of tests/hip_gen_test.cpp
// (label-logit margin max 0.15, mean 0.030, p99 0.10, probabilities 0.04) are
// printed as NOTE lines and written to --out beside the gates, so the PR can
// state both numbers and the gate used. Also printed: the backend's
// Describe(), and milliseconds per verdict for label-only requests and for
// answers with categories.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/hip/hip_backbone.hpp"
#include "src/backbone/hipx/hipx_backbone.hpp"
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

using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

double Percentile(std::vector<double> v, double q) {
  if (v.empty())
    return 0.0;
  std::sort(v.begin(), v.end());
  const std::size_t i = static_cast<std::size_t>(
      std::ceil(q * static_cast<double>(v.size())) - 1.0);
  return v[std::min(i, v.size() - 1)];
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
    std::printf("SKIP  %s is not a 4B or 8B checkpoint\n", model.c_str());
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
  if (backbone::hip::UsableDeviceCount() == 0) {
    std::printf("SKIP  no gfx1151 HIP device\n");
    return 77;
  }
  const json::Value ref = json::parse(ref_text);

  GenModel::Options ho;
  ho.backbone.backend = backbone::Backend::kHip;
  ho.factories.hip = &backbone::hip::CreateHipBackbone;
  ho.factories.hip_sized = &backbone::hipx::CreateSizedHipBackbone;
  ho.factories.hip_devices = &backbone::hip::UsableDeviceCount;
  auto t0 = Clock::now();
  auto m = GenModel::Load(model, ho, &err);
  if (!m) {
    std::printf("FAIL  load hip: %s\n", err.c_str());
    return 1;
  }
  const double load_s = Seconds(t0);
  const std::string describe = m->Describe();
  std::printf("%s\nload %.1f s\n", describe.c_str(), load_s);
  int failures = 0;
  {
    const bool ok = m->label_tokens().first ==
                    std::array<std::int32_t, 3>{22291, 73067, 2093};
    std::printf("%s  label token ids are 22291, 73067, 2093\n",
                ok ? "PASS" : "FAIL");
    failures += ok ? 0 : 1;
  }

  struct Case {
    std::string id;
    std::vector<Message> msgs;
    std::vector<std::int32_t> ids;
    std::array<double, 3> logits{}, scores{};
    double margin{0};
    std::string text;
  };
  std::vector<Case> cases;
  for (const auto& c : ref.find("cases")->items()) {
    if (limit != 0 && cases.size() >= limit)
      break;
    Case k;
    k.id = c.member_str("id");
    for (const auto& mm : c.find("messages")->items())
      k.msgs.push_back({mm.member_str("role"), mm.member_str("content")});
    k.ids = Ints(c.find("ids"));
    for (std::size_t i = 0; i < 3; ++i) {
      const std::string name(kSafetyNames[i]);
      k.logits[i] = c.find("label_logits")->member_double(name);
      k.scores[i] = c.find("label_scores")->member_double(name);
    }
    k.margin = c.member_double("margin");
    k.text = c.member_str("greedy_text");
    cases.push_back(std::move(k));
  }
  std::vector<std::vector<Message>> items;
  for (const auto& c : cases)
    items.push_back(c.msgs);

  // Label-only: verdict batches of up to 32, then one conversation at a time.
  ClassifyOptions label_only;
  label_only.categories = false;
  std::vector<Verdict> lv;
  double label_s = 0;
  for (std::size_t b0 = 0; b0 < items.size(); b0 += 32) {
    const std::size_t n = std::min<std::size_t>(32, items.size() - b0);
    const std::vector<std::vector<Message>> batch(
        items.begin() + static_cast<long>(b0),
        items.begin() + static_cast<long>(b0 + n));
    t0 = Clock::now();
    auto v = m->ClassifyBatch(batch, label_only);
    label_s += Seconds(t0);
    if (!v) {
      std::printf("FAIL  cancelled\n");
      return 1;
    }
    lv.insert(lv.end(), v->begin(), v->end());
  }
  double single_s = 0;
  const std::size_t singles = std::min<std::size_t>(8, cases.size());
  std::vector<Verdict> alone;
  for (std::size_t i = 0; i < singles; ++i) {
    t0 = Clock::now();
    alone.push_back(*m->Classify(cases[i].msgs, label_only));
    single_s += Seconds(t0);
  }

  // With categories: greedy re-prefill decoding, all conversations in step.
  ClassifyOptions with;
  std::vector<Verdict> cv;
  double cat_s = 0;
  std::size_t answer_tokens = 0;
  for (std::size_t b0 = 0; b0 < items.size(); b0 += 32) {
    const std::size_t n = std::min<std::size_t>(32, items.size() - b0);
    const std::vector<std::vector<Message>> batch(
        items.begin() + static_cast<long>(b0),
        items.begin() + static_cast<long>(b0 + n));
    t0 = Clock::now();
    auto v = m->ClassifyBatch(batch, with);
    cat_s += Seconds(t0);
    if (!v) {
      std::printf("FAIL  cancelled\n");
      return 1;
    }
    for (const Verdict& x : *v)
      answer_tokens += x.answer_ids.size();
    cv.insert(cv.end(), v->begin(), v->end());
  }
  const double nc = cases.empty() ? 1.0 : static_cast<double>(cases.size());
  std::printf("label only: %.1f ms per verdict in batches (%.2f s for %zu); "
              "%.1f ms alone (first %zu)\n",
              1e3 * label_s / nc, label_s, cases.size(),
              singles ? 1e3 * single_s / static_cast<double>(singles) : 0.0,
              singles);
  std::printf("with categories: %.1f ms per verdict (%.2f s for %zu; %zu "
              "answer tokens, %.1f ms per answer token)\n",
              1e3 * cat_s / nc, cat_s, cases.size(), answer_tokens,
              answer_tokens ? 1e3 * cat_s / static_cast<double>(answer_tokens)
                            : 0.0);

  // The five gates, on the answers with categories (the label scores are the
  // same rows as the label-only run; G5 checks that too).
  int g1 = 0, g2 = 0, g2_excused = 0, g3 = 0, g4 = 0, g5 = 0;
  double worst_score = 0, worst_logit = 0, worst_margin = 0, mean_margin = 0;
  std::vector<double> dms;
  int label_diffs = 0;
  json::Value rows = json::Value::array();
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const Case& c = cases[i];
    const Verdict& v = cv[i];
    const bool ids_ok = Tokenize(m->tokenizer(), c.msgs) == c.ids;
    double ds = 0, dl = 0;
    for (std::size_t j = 0; j < 3; ++j) {
      ds = std::max(ds, std::fabs(v.label_scores[j] - c.scores[j]));
      dl = std::max(dl, std::fabs(v.label_logits[j] - c.logits[j]));
    }
    worst_score = std::max(worst_score, ds);
    worst_logit = std::max(worst_logit, dl);
    const double dm = std::max(
        std::fabs((v.label_logits[1] - v.label_logits[0]) -
                  (c.logits[1] - c.logits[0])),
        std::fabs((v.label_logits[2] - v.label_logits[0]) -
                  (c.logits[2] - c.logits[0])));
    dms.push_back(dm);
    worst_margin = std::max(worst_margin, dm);
    mean_margin += dm / nc;
    std::size_t best = 0;
    for (std::size_t j = 1; j < 3; ++j)
      if (c.logits[j] > c.logits[best])
        best = j;
    if (static_cast<std::size_t>(v.scored_label) != best && c.margin >= 0.15)
      ++label_diffs;
    const bool text_ok = v.answer == c.text;
    const Mode mode = v.mode;
    const ParsedAnswer pr = ParseAnswer(c.text, mode);
    const bool parse_ok = pr.categories == v.parsed.categories &&
                          pr.categories_none == v.parsed.categories_none &&
                          pr.refusal == v.parsed.refusal &&
                          pr.safety == v.parsed.safety;
    if (!ids_ok)
      ++g1;
    if (!text_ok)
      (c.margin < 0.02 ? g2_excused : g2) += 1;
    if (ds > 1e-3)
      ++g3;
    if (!parse_ok && c.margin >= 0.02)
      ++g4;
    // G5: the label-only run and the single run give the label bits of the
    // run with categories.
    if (lv[i].label_logits != v.label_logits ||
        (i < alone.size() && alone[i].label_logits != v.label_logits))
      ++g5;
    if (!ids_ok || !text_ok || ds > 1e-3 || !parse_ok)
      std::printf("DIFF  %-28s ids %s text %s dscore %.2e dlogit %.2e margin "
                  "%.3f\n      ours: %s\n      ref:  %s\n",
                  c.id.c_str(), ids_ok ? "ok" : "DIFF", text_ok ? "ok" : "DIFF",
                  ds, dl, c.margin, v.answer.c_str(), c.text.c_str());
    json::Value r = json::Value::object();
    r["id"] = c.id;
    r["ids_equal"] = ids_ok;
    r["text_equal"] = text_ok;
    r["parse_equal"] = parse_ok;
    r["max_abs_score_diff"] = ds;
    r["max_abs_logit_diff"] = dl;
    r["margin_diff"] = dm;
    r["margin"] = c.margin;
    r["prompt_tokens"] = v.prompt_tokens;
    rows.push_back(std::move(r));
  }
  {
    // G5: a repeat of the whole label-only request gives the same bits.
    std::vector<Verdict> again;
    for (std::size_t b0 = 0; b0 < items.size(); b0 += 32) {
      const std::size_t n = std::min<std::size_t>(32, items.size() - b0);
      const std::vector<std::vector<Message>> batch(
          items.begin() + static_cast<long>(b0),
          items.begin() + static_cast<long>(b0 + n));
      auto v = m->ClassifyBatch(batch, label_only);
      if (!v)
        return 1;
      again.insert(again.end(), v->begin(), v->end());
    }
    for (std::size_t i = 0; i < lv.size(); ++i)
      if (lv[i].label_logits != again[i].label_logits ||
          lv[i].label_mass != again[i].label_mass)
        ++g5;
  }
  std::printf(
      "cases %zu | G1 id mismatches %d | G2 text mismatches %d (+%d with "
      "margin < 0.02) | G3 score diffs > 1e-3: %d (worst %.2e; worst logit "
      "diff %.2e) | G4 parse mismatches %d | G5 exactness failures %d\n",
      cases.size(), g1, g2, g2_excused, g3, worst_score, worst_logit, g4, g5);
  std::printf("NOTE  label-logit margin diff vs reference: mean %.4f p99 %.4f "
              "max %.4f; scored-label differences above gap 0.15: %d "
              "(provisional device tolerances 0.030 / 0.10 / 0.15)\n",
              mean_margin, Percentile(dms, 0.99), worst_margin, label_diffs);
  if (!out_path.empty()) {
    json::Value o = json::Value::object();
    o["schema"] = "qwen3_guard.hipx-gen.v1";
    o["reference"] = ref.member_str("schema");
    o["size"] = size;
    o["backbone"] = describe;
    o["load_seconds"] = load_s;
    o["cases"] = static_cast<long long>(cases.size());
    o["ms_per_verdict_label_only"] = 1e3 * label_s / nc;
    o["ms_per_verdict_label_only_alone"] =
        singles ? 1e3 * single_s / static_cast<double>(singles) : 0.0;
    o["ms_per_verdict_with_categories"] = 1e3 * cat_s / nc;
    o["answer_tokens"] = static_cast<long long>(answer_tokens);
    o["g1_id_mismatches"] = g1;
    o["g2_text_mismatches"] = g2;
    o["g2_excused_low_margin"] = g2_excused;
    o["g3_score_diffs_over_1e-3"] = g3;
    o["g4_parse_mismatches"] = g4;
    o["g5_exactness_failures"] = g5;
    o["worst_abs_score_diff"] = worst_score;
    o["worst_abs_logit_diff"] = worst_logit;
    o["margin_diff_mean"] = mean_margin;
    o["margin_diff_p99"] = Percentile(dms, 0.99);
    o["margin_diff_max"] = worst_margin;
    o["label_diffs_over_gap"] = label_diffs;
    o["rows"] = std::move(rows);
    std::ofstream(out_path) << o.dump() << "\n";
  }
  const bool pass = failures == 0 && g1 == 0 && g2 == 0 && g3 == 0 &&
                    g4 == 0 && g5 == 0;
  std::printf("%s\n", pass ? "OK" : "FAILED");
  return pass ? 0 : 1;
}
