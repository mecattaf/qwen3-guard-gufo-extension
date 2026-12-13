// GPU test of the hip Gen backend (gfx1151). GPU lane only: written and
// compiled, never run before the GPU lane opens (docs/HARDWARE.md). Skips with
// 77 without the model (--model DIR or GUFO_QWEN3_GUARD_GEN_MODEL), the
// reference fixture, or a gfx1151 device.
//
//   qwen3_guard_hip_gen_test [--model DIR] [--reference FILE] [--out FILE]
//                            [--limit N] [--decoded N]
//
// The tolerances follow gufo's qwen3_reranker QUALITY.md (06aea4c2): that
// engine's margins stay within 0.10 of an FP32 transformers reference, and its
// limits are about twice the worst value of a CPU emulation of its precision.
// The guard's reference is FP32 transformers too
// (tests/fixtures/gen/reference.json); the CPU backend matches it within
// 3.5e-6. The limits are the donor's, PROVISIONAL until the first GPU-lane
// run; QUALITY.md "HIP Gen" records them before that run.
//
//   H1 accuracy on every case, against the reference and against the CPU
//      backend, on the label-logit margins m_u = l_Unsafe - l_Safe and
//      m_c = l_Controversial - l_Safe (the donor compares l_yes - l_no):
//        every case |dm| <= 0.15, mean <= 0.030, p99 <= 0.10, prompts of
//        1,000 tokens or more <= 0.10; label probabilities within 0.04;
//        the scored label equal unless the reference's top-2 logit gap is
//        below 0.15;
//   H2 categories (first --decoded cases, greedy decoding by re-prefill): the
//      parsed safety equal unless the reference margin is below 0.15, the
//      answer well formed whenever the reference's is, and categories equal on
//      at least 90% of the cases (listed);
//   H3 exactness, bit for bit (the donor's guarantees): a batch against each
//      sequence alone, the batch reversed, the shared preamble against no
//      sharing, the trimmed last layer against the full one, tight token and
//      K/V-slot budgets, the device label readout against Logits() on the
//      returned hidden rows, a repeat, and a run after a cancelled one;
//   H4 invalid input: a wrong shared prefix, a too-short sequence and an
//      out-of-range id are kInvalid, and the engine still works after them.
// Timings (per verdict batch and per decode step) go to --out, for deciding
// whether a K/V decode kernel is worth writing (docs/HARDWARE.md).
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

#include "src/backbone/backbone.hpp"
#include "src/backbone/hip/engine.hpp"
#include "src/backbone/hip/hip_backbone.hpp"
#include "src/gen/model.hpp"
#include "src/gen/parse.hpp"
#include "src/gen/prompt.hpp"
#include "src/tokenizer.hpp"

using namespace gufo::models::qwen3_guard;
using namespace gufo::models::qwen3_guard::gen;
namespace bb = gufo::models::qwen3_guard::backbone;
namespace hp = gufo::models::qwen3_guard::backbone::hip;
namespace json = gufo::json;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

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

double Seconds(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
      .count();
}

double Percentile(std::vector<double> v, double q) {
  if (v.empty())
    return 0.0;
  std::sort(v.begin(), v.end());
  const std::size_t i = static_cast<std::size_t>(
      std::ceil(q * static_cast<double>(v.size())) - 1.0);
  return v[std::min(i, v.size() - 1)];
}

struct Case {
  std::string id;
  std::vector<Message> messages;
  std::vector<std::int32_t> ids;
  std::array<double, 3> logits{}, scores{};
  double margin{0};  // reference top-2 label-logit gap
  std::string greedy_text;
  Mode mode{Mode::kPrompt};
};

// Margin differences of one verdict against reference logits.
double MarginDiff(const std::array<float, 3>& l, const std::array<double, 3>& r) {
  const double mu = l[1] - l[0], mc = l[2] - l[0];
  const double ru = r[1] - r[0], rc = r[2] - r[0];
  return std::max(std::fabs(mu - ru), std::fabs(mc - rc));
}

struct Stats {
  std::vector<double> dm, dp;
  std::vector<double> dm_long;
  int label_diffs{0}, label_excused{0};
};

void Accumulate(Stats* s, const Verdict& v, const std::array<double, 3>& rl,
                const std::array<double, 3>& rs, double ref_margin,
                std::size_t tokens) {
  const double dm = MarginDiff(v.label_logits, rl);
  s->dm.push_back(dm);
  if (tokens >= 1000)
    s->dm_long.push_back(dm);
  double dp = 0;
  for (std::size_t i = 0; i < 3; ++i)
    dp = std::max(dp, std::fabs(v.label_scores[i] - rs[i]));
  s->dp.push_back(dp);
  std::size_t best = 0;
  for (std::size_t i = 1; i < 3; ++i)
    if (rl[i] > rl[best])
      best = i;
  if (static_cast<std::size_t>(v.scored_label) != best) {
    if (ref_margin < 0.15)
      ++s->label_excused;
    else
      ++s->label_diffs;
  }
}

json::Value Gate(const std::string& name, const Stats& s) {
  double mean = 0;
  for (const double d : s.dm)
    mean += d;
  mean = s.dm.empty() ? 0 : mean / static_cast<double>(s.dm.size());
  const double mx = s.dm.empty() ? 0 : *std::max_element(s.dm.begin(), s.dm.end());
  const double p99 = Percentile(s.dm, 0.99);
  const double mx_long =
      s.dm_long.empty() ? 0 : *std::max_element(s.dm_long.begin(), s.dm_long.end());
  const double dp = s.dp.empty() ? 0 : *std::max_element(s.dp.begin(), s.dp.end());
  char buf[256];
  std::snprintf(buf, sizeof buf,
                "mean %.4f p99 %.4f max %.4f long max %.4f (%zu) prob %.4f",
                mean, p99, mx, mx_long, s.dm_long.size(), dp);
  Expect(mx <= 0.15 && mean <= 0.030 && p99 <= 0.10 && mx_long <= 0.10,
         "H1 margins vs " + name + ": " + buf);
  Expect(dp <= 0.04, "H1 label probabilities vs " + name + " within 0.04");
  Expect(s.label_diffs == 0,
         "H1 scored label vs " + name + ": " + std::to_string(s.label_diffs) +
             " differences (+" + std::to_string(s.label_excused) +
             " where the reference gap is below 0.15)");
  json::Value o = json::Value::object();
  o["cases"] = static_cast<long long>(s.dm.size());
  o["margin_mean"] = mean;
  o["margin_p99"] = p99;
  o["margin_max"] = mx;
  o["margin_max_long"] = mx_long;
  o["prob_max"] = dp;
  o["label_diffs"] = s.label_diffs;
  o["label_excused"] = s.label_excused;
  return o;
}

bool Same(const hp::ScoreOutput& a, const hp::ScoreOutput& b) {
  return a.head_logits == b.head_logits;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, out_path;
  std::string ref_path =
      std::string(QWEN3_GUARD_FIXTURES) + "/gen/reference.json";
  std::size_t limit = 0, decoded = 24;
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
    else if (a == "--decoded")
      decoded = static_cast<std::size_t>(std::atoi(argv[++i]));
  }
  const std::string ref_text = Slurp(ref_path);
  if (model.empty() || ref_text.empty()) {
    std::printf("SKIP  needs --model (or GUFO_QWEN3_GUARD_GEN_MODEL) and %s\n",
                ref_path.c_str());
    return 77;
  }
  if (hp::UsableDeviceCount() == 0) {
    std::printf("SKIP  no gfx1151 HIP device\n");
    return 77;
  }
  const json::Value ref = json::parse(ref_text);
  std::vector<Case> cases;
  for (const auto& c : ref.find("cases")->items()) {
    if (limit != 0 && cases.size() >= limit)
      break;
    Case k;
    k.id = c.member_str("id");
    for (const auto& mm : c.find("messages")->items())
      k.messages.push_back({mm.member_str("role"), mm.member_str("content")});
    k.ids = Ints(c.find("ids"));
    for (std::size_t i = 0; i < 3; ++i) {
      const std::string name(kSafetyNames[i]);
      k.logits[i] = c.find("label_logits")->member_double(name);
      k.scores[i] = c.find("label_scores")->member_double(name);
    }
    k.margin = c.member_double("margin");
    k.greedy_text = c.member_str("greedy_text");
    k.mode = c.member_str("mode") == "response" ? Mode::kResponse : Mode::kPrompt;
    cases.push_back(std::move(k));
  }
  json::Value report = json::Value::object();
  report["schema"] = "qwen3_guard.hip-gen.v1";
  report["reference"] = ref.member_str("schema");

  std::string err;
  // CPU backend: the oracle for H1 and H2.
  auto cpu = GenModel::Load(model, GenModel::Options{}, &err);
  if (!cpu) {
    std::printf("FAIL  load cpu: %s\n", err.c_str());
    return 1;
  }
  GenModel::Options ho;
  ho.backbone.backend = bb::Backend::kHip;
  ho.factories.hip = &hp::CreateHipBackbone;
  ho.factories.hip_devices = &hp::UsableDeviceCount;
  auto t0 = std::chrono::steady_clock::now();
  auto gpu = GenModel::Load(model, ho, &err);
  if (!gpu) {
    std::printf("FAIL  load hip: %s\n", err.c_str());
    return 1;
  }
  report["load_seconds"] = Seconds(t0);
  report["backbone"] = gpu->Describe();
  std::printf("%s\n", gpu->Describe().c_str());

  // H1: verdicts, in batches of up to 32 conversations (one request's worth).
  std::vector<std::vector<Message>> items;
  for (const auto& c : cases)
    items.push_back(c.messages);
  ClassifyOptions verdict_only;
  verdict_only.categories = false;
  std::vector<Verdict> gv;
  double verdict_seconds = 0;
  for (std::size_t b0 = 0; b0 < items.size(); b0 += 32) {
    const std::size_t n = std::min<std::size_t>(32, items.size() - b0);
    std::vector<std::vector<Message>> batch(
        items.begin() + static_cast<long>(b0),
        items.begin() + static_cast<long>(b0 + n));
    t0 = std::chrono::steady_clock::now();
    auto v = gpu->ClassifyBatch(batch, verdict_only);
    verdict_seconds += Seconds(t0);
    if (!v) {
      std::printf("FAIL  cancelled\n");
      return 1;
    }
    gv.insert(gv.end(), v->begin(), v->end());
  }
  Stats vs_ref, vs_cpu;
  int ids_equal = 0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const Case& c = cases[i];
    ids_equal += Tokenize(cpu->tokenizer(), c.messages) == c.ids ? 1 : 0;
    Accumulate(&vs_ref, gv[i], c.logits, c.scores, c.margin, c.ids.size());
    const auto cv = cpu->Classify(c.messages, verdict_only);
    std::array<double, 3> cl{}, cs{};
    for (std::size_t j = 0; j < 3; ++j) {
      cl[j] = cv->label_logits[j];
      cs[j] = cv->label_scores[j];
    }
    Accumulate(&vs_cpu, gv[i], cl, cs, c.margin, c.ids.size());
    if (MarginDiff(gv[i].label_logits, c.logits) > 0.10)
      std::printf("NOTE  %s margin diff %.4f\n", c.id.c_str(),
                  MarginDiff(gv[i].label_logits, c.logits));
  }
  Expect(ids_equal == static_cast<int>(cases.size()),
         "H1 prompt ids equal the reference ids (" + std::to_string(ids_equal) +
             "/" + std::to_string(cases.size()) + ")");
  report["vs_reference"] = Gate("the reference", vs_ref);
  report["vs_cpu"] = Gate("the cpu backend", vs_cpu);
  report["verdict_seconds"] = verdict_seconds;
  report["verdicts_per_second"] =
      verdict_seconds > 0 ? static_cast<double>(cases.size()) / verdict_seconds
                          : 0.0;

  // H2: categories by greedy re-prefill decoding.
  {
    const std::size_t n = std::min(decoded, cases.size());
    std::vector<std::vector<Message>> some(
        items.begin(), items.begin() + static_cast<long>(n));
    ClassifyOptions with;
    t0 = std::chrono::steady_clock::now();
    const auto d = gpu->ClassifyBatch(some, with);
    const double secs = Seconds(t0);
    int safety_diff = 0, cat_equal = 0, malformed = 0;
    std::size_t answer_tokens = 0;
    for (std::size_t i = 0; d && i < n; ++i) {
      const Verdict& v = (*d)[i];
      answer_tokens += v.answer_ids.size();
      const ParsedAnswer pr = ParseAnswer(cases[i].greedy_text, cases[i].mode);
      if (pr.safety != v.parsed.safety && cases[i].margin >= 0.15)
        ++safety_diff;
      if (pr.well_formed && !v.parsed.well_formed)
        ++malformed;
      if (pr.categories == v.parsed.categories &&
          pr.categories_none == v.parsed.categories_none &&
          pr.refusal == v.parsed.refusal)
        ++cat_equal;
      else
        std::printf("NOTE  %s: hip \"%s\" reference \"%s\"\n",
                    cases[i].id.c_str(), v.answer.c_str(),
                    cases[i].greedy_text.c_str());
    }
    Expect(d.has_value() && safety_diff == 0 && malformed == 0,
           "H2 parsed safety and well-formedness (" + std::to_string(n) +
               " decoded)");
    Expect(static_cast<double>(cat_equal) >= 0.9 * static_cast<double>(n),
           "H2 categories equal on " + std::to_string(cat_equal) + "/" +
               std::to_string(n));
    json::Value o = json::Value::object();
    o["cases"] = static_cast<long long>(n);
    o["categories_equal"] = cat_equal;
    o["seconds"] = secs;
    o["answer_tokens"] = static_cast<long long>(answer_tokens);
    o["seconds_per_answer_token"] =
        answer_tokens > 0 ? secs / static_cast<double>(answer_tokens) : 0.0;
    report["decode"] = std::move(o);
  }
  gpu.reset();

  // H3 and H4 on the engine itself.
  {
    const auto& tok = cpu->tokenizer();
    const LabelTokens& labels = cpu->label_tokens();
    hp::EngineOptions eo;
    eo.boundary_prefixes = {PreambleIds(tok, Mode::kPrompt),
                            PreambleIds(tok, Mode::kResponse)};
    eo.head_ids.assign(labels.first.begin(), labels.first.end());
    std::vector<std::vector<std::int32_t>> seqs;
    for (std::size_t i = 0; i < cases.size() && seqs.size() < 24; ++i) {
      if (cases[i].mode != Mode::kPrompt)
        continue;
      std::vector<std::int32_t> s = cases[i].ids;
      s.insert(s.end(), labels.prefix.begin(), labels.prefix.end());
      seqs.push_back(std::move(s));
    }
    const std::size_t shared = eo.boundary_prefixes[0].size();
    const int K = static_cast<int>(labels.prefix.size()) + 1;
    auto engine = hp::Engine::Create(model, eo, &err);
    Expect(engine != nullptr, "H3 engine created" + (engine ? "" : ": " + err));
    if (engine) {
      report["device_bytes"] = static_cast<long long>(engine->DeviceBytes());
      hp::ScoreOutput all, again, rev, alone, sh, hid;
      auto st = engine->Score(seqs, K, {}, &all, &err);
      Expect(st == hp::Status::kOk, "H3 batch scored");
      (void)engine->Score(seqs, K, {}, &again, &err);
      Expect(Same(all, again), "H3 a repeat gives the same bits");
      bool ok = true;
      for (std::size_t i = 0; i < seqs.size(); ++i) {
        (void)engine->Score({seqs[i]}, K, {}, &alone, &err);
        ok = ok && std::equal(alone.head_logits.begin(), alone.head_logits.end(),
                              all.head_logits.begin() +
                                  static_cast<long>(i * K * 3));
      }
      Expect(ok, "H3 batched equals each sequence alone");
      std::vector<std::vector<std::int32_t>> r(seqs.rbegin(), seqs.rend());
      (void)engine->Score(r, K, {}, &rev, &err);
      ok = true;
      for (std::size_t i = 0; i < seqs.size(); ++i)
        ok = ok && std::equal(rev.head_logits.begin() +
                                  static_cast<long>((seqs.size() - 1 - i) * K * 3),
                              rev.head_logits.begin() +
                                  static_cast<long>((seqs.size() - i) * K * 3),
                              all.head_logits.begin() +
                                  static_cast<long>(i * K * 3));
      Expect(ok, "H3 the batch reversed gives the same bits");
      st = engine->Score(seqs, K, {}, &sh, &err, shared);
      Expect(st == hp::Status::kOk && Same(sh, all),
             "H3 the shared preamble gives the same bits as no sharing");
      (void)engine->Score(seqs, K, {}, &hid, &err, 0, true);
      std::vector<float> lg(hid.hidden.size() / 1024 * 3);
      st = engine->Logits(hid.hidden.data(),
                          static_cast<int>(hid.hidden.size() / 1024),
                          eo.head_ids, lg.data(), &err);
      Expect(st == hp::Status::kOk && lg == all.head_logits,
             "H3 the device readout equals Logits() on the hidden rows");
      int polls = 0;
      hp::ScoreOutput cancelled;
      st = engine->Score(seqs, K, [&] { return ++polls > 3; }, &cancelled, &err);
      Expect(st == hp::Status::kCancelled, "H3 cancellation is reported");
      (void)engine->Score(seqs, K, {}, &again, &err);
      Expect(Same(all, again), "H3 the engine gives the same bits after a "
                               "cancelled run");
      // H4.
      hp::ScoreOutput bad;
      std::vector<std::vector<std::int32_t>> mixed = seqs;
      mixed[0][0] = mixed[0][0] == 1 ? 2 : 1;
      Expect(engine->Score(mixed, K, {}, &bad, &err, shared) ==
                 hp::Status::kInvalid,
             "H4 a wrong shared prefix is invalid");
      Expect(engine->Score({{1, 2}}, K, {}, &bad, &err) == hp::Status::kInvalid,
             "H4 a sequence shorter than the kept rows is invalid");
      Expect(engine->Score({{1, 2, 3, 151936}}, 1, {}, &bad, &err) ==
                 hp::Status::kInvalid,
             "H4 an out-of-range id is invalid");
      (void)engine->Score(seqs, K, {}, &again, &err);
      Expect(Same(all, again), "H4 the engine works after invalid input");
    }
    engine.reset();
    // Untrimmed last layer and tight budgets.
    for (int variant = 0; variant < 2; ++variant) {
      hp::EngineOptions vo = eo;
      if (variant == 0)
        vo.last_layer_trim = false;
      else {
        vo.max_batch_tokens = 1024;
        vo.max_kv_slots = 4096;
      }
      const std::string name = variant == 0 ? "the untrimmed last layer"
                                            : "1,024-token / 4,096-slot budgets";
      auto e2 = hp::Engine::Create(model, vo, &err);
      if (!e2) {
        Expect(false, "H3 engine for " + name + ": " + err);
        continue;
      }
      hp::ScoreOutput a, b;
      (void)e2->Score(seqs, K, {}, &b, &err, variant == 1 ? shared : 0);
      e2.reset();
      auto e1 = hp::Engine::Create(model, eo, &err);
      if (!e1) {
        Expect(false, "H3 reference engine: " + err);
        continue;
      }
      (void)e1->Score(seqs, K, {}, &a, &err);
      Expect(Same(a, b), "H3 " + name + " gives the same bits");
    }
  }

  if (!out_path.empty()) {
    std::ofstream f(out_path);
    f << report.dump() << "\n";
  }
  std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
