// CPU parity of the SafeRL completion against the transformers FP32 reference
// (tests/fixtures/sizes/saferl-4b/reference.json, made by
// tools/reference/saferl_reference.py on the same weights):
//
//   qwen3_guard_saferl_parity_test [--model DIR] [--reference FILE]
//                                  [--out FILE] [--limit N]
//
// or GUFO_QWEN3_GUARD_SAFERL_MODEL (test code only). Skips with 77 without a
// model or a reference. The CPU backend is the test path; the shipped
// provider runs on the GPU only. Gates, per case in the first N:
//   G1 the prompt ids equal the reference ids;
//   G2 the top-1 token of the last prompt row equals the reference's;
//   G3 the greedy continuation (up to the reference's length, stop token
//      included) is identical on at least floor(10 * N / 12) cases (at least
//      one), and any divergence starts at a step whose reference top-2 logit
//      margin is below 0.25 (a divergence at a wider margin fails, whatever
//      the count).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/backbone/backbone.hpp"
#include "src/chat/complete.hpp"
#include "src/chat/prompt.hpp"
#include "src/tokenizer.hpp"

using namespace gufo::models::qwen3_guard;
using namespace gufo::models::qwen3_guard::chat;
namespace json = gufo::json;

namespace {

constexpr double kMarginGate = 0.25;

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

}  // namespace

int main(int argc, char** argv) {
  std::string model, out_path;
  std::string ref_path =
      std::string(QWEN3_GUARD_FIXTURES) + "/sizes/saferl-4b/reference.json";
  std::size_t limit = 0;
  if (const char* env = std::getenv("GUFO_QWEN3_GUARD_SAFERL_MODEL"))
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
    std::printf(
        "SKIP  needs --model (or GUFO_QWEN3_GUARD_SAFERL_MODEL) and %s\n",
        ref_path.c_str());
    return 77;
  }
  const json::Value ref = json::parse(ref_text);

  std::string err;
  backbone::BackboneOptions bo;
  bo.backend = backbone::Backend::kCpu;
  bo.output_head = true;
  auto bb = backbone::CreateBackbone(model, bo, &err);
  if (!bb) {
    std::printf("FAIL  load: %s\n", err.c_str());
    return 1;
  }
  auto tok = Tokenizer::Load(model, static_cast<std::size_t>(bb->config().vocab),
                             &err);
  if (!tok) {
    std::printf("FAIL  tokenizer: %s\n", err.c_str());
    return 1;
  }
  std::printf("%s\n", bb->Describe().c_str());

  int n = 0, g1 = 0, g2 = 0, identical = 0, bad_divergence = 0;
  json::Value rows = json::Value::array();
  for (const auto& c : ref.find("cases")->items()) {
    if (limit != 0 && static_cast<std::size_t>(n) >= limit)
      break;
    ++n;
    const std::string id = c.member_str("id");
    std::vector<Message> msgs;
    for (const auto& m : c.find("messages")->items())
      msgs.push_back({m.member_str("role"), m.member_str("content")});
    const std::vector<std::int32_t> ids = Tokenize(*tok, msgs);
    const bool ids_ok = ids == Ints(c.find("ids"));
    g1 += ids_ok ? 1 : 0;

    const std::vector<std::int32_t> want = Ints(c.find("greedy_ids"));
    std::vector<double> margins;
    for (const auto& x : c.find("greedy_margins")->items())
      margins.push_back(x.as_double());
    // The reference stops at the stop token and keeps it; so do the steps.
    std::vector<std::int32_t> got;
    std::vector<float> top_margin;
    CompleteOptions co;
    co.max_new_tokens = static_cast<int>(want.size());
    co.on_step = [&](std::int32_t t, float m) {
      got.push_back(t);
      top_margin.push_back(m);
    };
    (void)Complete(*bb, *tok, ids, co, bb->config().max_positions);
    const bool top1 = !got.empty() && !want.empty() && got[0] == want[0];
    g2 += top1 ? 1 : 0;
    std::size_t div = std::string::npos;
    for (std::size_t i = 0; i < want.size(); ++i)
      if (i >= got.size() || got[i] != want[i]) {
        div = i;
        break;
      }
    const bool same = div == std::string::npos;
    identical += same ? 1 : 0;
    double div_margin = -1;
    bool div_ok = true;
    if (!same) {
      div_margin = div < margins.size() ? margins[div] : 0.0;
      div_ok = div_margin < kMarginGate;
      bad_divergence += div_ok ? 0 : 1;
    }
    std::printf("%-22s ids %s  top1 %s  greedy %s", id.c_str(),
                ids_ok ? "ok" : "DIFF", top1 ? "ok" : "DIFF",
                same ? "identical" : "DIVERGES");
    if (!same)
      std::printf(" at step %zu (reference margin %.4f, %s)", div, div_margin,
                  div_ok ? "excused" : "NOT excused");
    std::printf("  [%zu tokens]\n", got.size());
    json::Value row = json::Value::object();
    row["id"] = id;
    row["ids_equal"] = ids_ok;
    row["top1_equal"] = top1;
    row["identical"] = same;
    row["divergence_step"] = same ? -1.0 : static_cast<double>(div);
    row["divergence_ref_margin"] = div_margin;
    rows.push_back(std::move(row));
  }
  const int need = std::max(1, static_cast<int>(10 * n / 12));
  const bool pass = n > 0 && g1 == n && g2 == n && identical >= need &&
                    bad_divergence == 0;
  std::printf(
      "G1 prompt ids %d/%d  G2 last-row top-1 %d/%d  G3 identical %d/%d "
      "(need %d), unexcused divergences %d\n%s\n",
      g1, n, g2, n, identical, n, need, bad_divergence, pass ? "PASS" : "FAIL");
  if (!out_path.empty()) {
    json::Value rep = json::Value::object();
    rep["schema"] = "qwen3_guard.saferl-parity-report.v1";
    rep["cases"] = std::move(rows);
    rep["pass"] = pass;
    std::ofstream(out_path) << rep.dump() << "\n";
  }
  return pass ? 0 : 1;
}
