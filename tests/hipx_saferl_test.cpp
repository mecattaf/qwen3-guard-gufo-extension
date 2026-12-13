// Device test (gfx1151), not run in the code round: the SafeRL parity gate on
// the 12 reference prompts through Backend::kHip, and tokens per second.
//
//   qwen3_guard_hipx_saferl_test [--model DIR] [--reference FILE] [--out FILE]
//                                [--limit N]
//
// or GUFO_QWEN3_GUARD_SAFERL_MODEL. Gates are those of saferl_parity_test
// (G1 prompt ids, G2 last-row top-1, G3 greedy continuation identical on at
// least floor(10 * N / 12) cases with every divergence at a reference margin
// below 0.25). The report holds each case's steps and seconds, and the
// overall tokens per second (prompt prefill included, re-run per step on a
// backend that keeps token ids).
// Skips with 77 without a model, a reference, or a gfx1151 device.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/backbone/backbone.hpp"
#include "src/backbone/hipx/hipx_backbone.hpp"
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
  bo.backend = backbone::Backend::kHip;
  bo.output_head = true;
  backbone::BackendFactories factories;
  factories.hip_sized = &backbone::hipx::CreateSizedHipBackbone;
  auto bb = backbone::CreateBackbone(model, bo, &err, factories);
  if (!bb) {
    std::printf("SKIP  no sized hip backbone: %s\n", err.c_str());
    return 77;
  }
  auto tok = Tokenizer::Load(model, static_cast<std::size_t>(bb->config().vocab),
                             &err);
  if (!tok) {
    std::printf("FAIL  tokenizer: %s\n", err.c_str());
    return 1;
  }
  std::printf("%s\n", bb->Describe().c_str());

  using Clock = std::chrono::steady_clock;
  int n = 0, g1 = 0, g2 = 0, identical = 0, bad_divergence = 0;
  long long tokens = 0;
  double seconds = 0;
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
    g1 += ids == Ints(c.find("ids")) ? 1 : 0;
    const std::vector<std::int32_t> want = Ints(c.find("greedy_ids"));
    std::vector<double> margins;
    for (const auto& x : c.find("greedy_margins")->items())
      margins.push_back(x.as_double());
    std::vector<std::int32_t> got;
    CompleteOptions co;
    co.max_new_tokens = static_cast<int>(want.size());
    co.on_step = [&](std::int32_t t, float) { got.push_back(t); };
    const auto t0 = Clock::now();
    (void)Complete(*bb, *tok, ids, co, bb->config().max_positions);
    const double s = std::chrono::duration<double>(Clock::now() - t0).count();
    seconds += s;
    tokens += static_cast<long long>(got.size());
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
    if (!same) {
      div_margin = div < margins.size() ? margins[div] : 0.0;
      bad_divergence += div_margin < kMarginGate ? 0 : 1;
    }
    std::printf("%-22s top1 %s greedy %s %.2fs %zu steps\n", id.c_str(),
                top1 ? "ok" : "DIFF", same ? "identical" : "DIVERGES", s,
                got.size());
    json::Value row = json::Value::object();
    row["id"] = id;
    row["top1_equal"] = top1;
    row["identical"] = same;
    row["divergence_step"] = same ? -1.0 : static_cast<double>(div);
    row["divergence_ref_margin"] = div_margin;
    row["seconds"] = s;
    row["steps"] = static_cast<double>(got.size());
    rows.push_back(std::move(row));
  }
  const int need = std::max(1, static_cast<int>(10 * n / 12));
  const bool pass = n > 0 && g1 == n && g2 == n && identical >= need &&
                    bad_divergence == 0;
  const double tps = seconds > 0 ? static_cast<double>(tokens) / seconds : 0;
  std::printf(
      "G1 %d/%d  G2 %d/%d  G3 identical %d/%d (need %d), unexcused %d; "
      "%lld tokens in %.1f s = %.2f tokens/s\n%s\n",
      g1, n, g2, n, identical, n, need, bad_divergence, tokens, seconds, tps,
      pass ? "PASS" : "FAIL");
  if (!out_path.empty()) {
    json::Value rep = json::Value::object();
    rep["schema"] = "qwen3_guard.hipx-saferl-report.v1";
    rep["cases"] = std::move(rows);
    rep["tokens"] = static_cast<double>(tokens);
    rep["seconds"] = seconds;
    rep["tokens_per_second"] = tps;
    rep["pass"] = pass;
    std::ofstream(out_path) << rep.dump() << "\n";
  }
  return pass ? 0 : 1;
}
