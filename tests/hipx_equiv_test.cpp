// GPU test (gfx1151): the sized hip backend (src/backbone/hipx, the
// generic-GEMM engine) against the 0.6B hip backend (src/backbone/hip, the
// qwen3_reranker engine) on Qwen3Guard-Gen-0.6B, the one checkpoint both run.
// GPU lane only (docs/HARDWARE.md): written and compiled, first run on the
// device by the hardware unit. Skips with 77 without the model (--model DIR or
// GUFO_QWEN3_GUARD_GEN_MODEL), the reference fixture, or a gfx1151 device.
//
//   qwen3_guard_hipx_equiv_test [--model DIR] [--reference FILE] [--out FILE]
//                               [--cases N] [--no-cpu]
//
// Inputs: N (default 8) conversations of tests/fixtures/gen/reference.json,
// as recorded token ids followed by the "Safety:" prefix: the longest case,
// the two longest response-mode cases, and cases spread evenly over the
// fixture. They do not fit one 4096-row forward, so hipx also splits them.
// Kept rows: the last 3 positions (the last prompt row and the two "Safety:"
// rows; the last predicts the label).
//
//   E1 hidden rows, hipx against hip: max |diff| over every kept row and
//      element <= 2e-2;
//   E2 label logits at the verdict row (the first token of " Safe",
//      " Unsafe", " Controversial"), hipx against hip: max |diff| <= 5e-2,
//      and the same label argmax for every case;
//   E3 hipx exactness, bit for bit: all cases in one call against each alone
//      and against the reverse order (a result never depends on the batch);
//      Forward on a state, whole and in two calls, against PrefillLast; the
//      device label readout against Logits() on the returned hidden rows;
//      an engine with max_rows 1 (one forward per sequence); a cancelled call
//      returns false and the next call gives the same bits; an out-of-range
//      id throws std::invalid_argument and the backend still works.
// Not gated (printed and written to --out): both GPU backends against the
// CPU backend, and the time of each backend's batch.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <gufo/ext/json.hpp>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/backbone/backbone.hpp"
#include "src/backbone/hip/hip_backbone.hpp"
#include "src/backbone/hipx/engine.hpp"
#include "src/backbone/hipx/hipx_backbone.hpp"

namespace bb = gufo::models::qwen3_guard::backbone;
namespace hp = gufo::models::qwen3_guard::backbone::hip;
namespace hx = gufo::models::qwen3_guard::backbone::hipx;
namespace json = gufo::json;

namespace {

constexpr int kKeepLast = 3;
constexpr double kHiddenLimit = 2e-2;
constexpr double kLogitLimit = 5e-2;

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

double MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i)
    m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return a.size() == b.size() ? m : INFINITY;
}

double MaxAbs(const std::vector<float>& a) {
  double m = 0;
  for (const float v : a)
    m = std::max(m, std::fabs(static_cast<double>(v)));
  return m;
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Run {
  std::vector<float> hidden;  // cases x kKeepLast x H
  std::vector<float> labels;  // cases x kKeepLast x 3
  double seconds{0};
  bool ok{false};
};

Run Prefill(bb::Backbone& b, const std::vector<std::vector<std::int32_t>>& seqs,
            const std::vector<std::int32_t>& label_ids,
            const std::function<bool()>& cancelled = {}) {
  Run r;
  const std::size_t H = static_cast<std::size_t>(b.config().hidden);
  r.hidden.assign(seqs.size() * kKeepLast * H, 0.0F);
  r.labels.assign(seqs.size() * kKeepLast * label_ids.size(), 0.0F);
  const auto t0 = std::chrono::steady_clock::now();
  r.ok = b.PrefillLast(seqs, kKeepLast, 0, label_ids, r.labels.data(),
                       r.hidden.data(), cancelled);
  r.seconds = Seconds(t0);
  return r;
}

// The verdict-row label logits (the last kept row of each case).
std::vector<float> VerdictRows(const std::vector<float>& labels,
                               std::size_t cases) {
  std::vector<float> out;
  for (std::size_t i = 0; i < cases; ++i)
    for (std::size_t c = 0; c < 3; ++c)
      out.push_back(labels[(i * kKeepLast + kKeepLast - 1) * 3 + c]);
  return out;
}

int ArgMax3(const float* v) {
  int best = 0;
  for (int c = 1; c < 3; ++c)
    if (v[c] > v[best])
      best = c;
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, out_path;
  std::string ref_path =
      std::string(QWEN3_GUARD_FIXTURES) + "/gen/reference.json";
  std::size_t want = 8;
  bool with_cpu = true;
  if (const char* env = std::getenv("GUFO_QWEN3_GUARD_GEN_MODEL"))
    model = env;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--no-cpu")
      with_cpu = false;
    else if (i + 1 < argc && a == "--model")
      model = argv[++i];
    else if (i + 1 < argc && a == "--reference")
      ref_path = argv[++i];
    else if (i + 1 < argc && a == "--out")
      out_path = argv[++i];
    else if (i + 1 < argc && a == "--cases")
      want = static_cast<std::size_t>(std::max(1, std::atoi(argv[++i])));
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

  // Inputs: recorded prompt ids + "Safety:".
  const json::Value ref = json::parse(ref_text);
  const json::Value* lt = ref.find("label_tokens");
  const std::vector<std::int32_t> prefix = Ints(lt->find("prefix"));
  const std::vector<std::int32_t> label_ids = Ints(lt->find("first"));
  struct Case {
    std::string id, mode;
    std::vector<std::int32_t> seq;
  };
  std::vector<Case> all;
  for (const auto& c : ref.find("cases")->items()) {
    Case k{c.member_str("id"), c.member_str("mode"), Ints(c.find("ids"))};
    k.seq.insert(k.seq.end(), prefix.begin(), prefix.end());
    all.push_back(std::move(k));
  }
  std::vector<std::size_t> pick;
  auto take = [&](std::size_t i) {
    if (pick.size() < want && i < all.size() &&
        std::find(pick.begin(), pick.end(), i) == pick.end())
      pick.push_back(i);
  };
  std::vector<std::size_t> order(all.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return all[a].seq.size() > all[b].seq.size();
  });
  if (!order.empty())
    take(order[0]);
  int responses = 0;
  for (const std::size_t i : order)
    if (all[i].mode == "response" && responses < 2 &&
        std::find(pick.begin(), pick.end(), i) == pick.end()) {
      take(i);
      ++responses;
    }
  for (std::size_t s = 0; pick.size() < want && s < 4 * want; ++s)
    take(static_cast<std::size_t>(std::llround(
        static_cast<double>(s % want) * static_cast<double>(all.size() - 1) /
        static_cast<double>(std::max<std::size_t>(want - 1, 1)))) +
         s / want);
  std::vector<std::vector<std::int32_t>> seqs;
  std::size_t tokens = 0;
  for (const std::size_t i : pick) {
    seqs.push_back(all[i].seq);
    tokens += all[i].seq.size();
    std::printf("case  %s (%s, %zu tokens)\n", all[i].id.c_str(),
                all[i].mode.c_str(), all[i].seq.size());
  }
  const std::size_t n = seqs.size();
  std::printf("%zu cases, %zu tokens\n", n, tokens);

  json::Value report = json::Value::object();
  report["schema"] = "qwen3_guard.hipx-equiv.v1";
  report["cases"] = static_cast<long long>(n);
  report["tokens"] = static_cast<long long>(tokens);

  std::string err;
  bb::BackboneOptions ho;
  ho.backend = bb::Backend::kHip;
  ho.readout_ids = label_ids;
  auto hip = hp::CreateHipBackbone(model, ho, &err);
  if (!hip) {
    std::printf("FAIL  load hip: %s\n", err.c_str());
    return 1;
  }
  auto t0 = std::chrono::steady_clock::now();
  auto hipx = hx::CreateSizedHipBackbone(model, ho, &err);
  if (!hipx) {
    std::printf("FAIL  load hipx: %s\n", err.c_str());
    return 1;
  }
  report["hipx_load_seconds"] = Seconds(t0);
  report["hip"] = hip->Describe();
  report["hipx"] = hipx->Describe();
  report["hipx_weight_bytes"] = static_cast<long long>(hipx->WeightBytes());
  std::printf("%s\n%s\n", hip->Describe().c_str(), hipx->Describe().c_str());
  Expect(!hipx->KeepsKv() && hipx->backend() == bb::Backend::kHip,
         "hipx states keep token ids (KeepsKv false) on Backend::kHip");

  // E1, E2.
  const Run a = Prefill(*hip, seqs, label_ids);
  const Run b = Prefill(*hipx, seqs, label_ids);
  Expect(a.ok && b.ok, "both backends ran the batch");
  const double dh = MaxAbsDiff(b.hidden, a.hidden);
  const std::vector<float> va = VerdictRows(a.labels, n);
  const std::vector<float> vb = VerdictRows(b.labels, n);
  const double dl = MaxAbsDiff(vb, va);
  int argmax_diff = 0;
  for (std::size_t i = 0; i < n; ++i)
    argmax_diff += ArgMax3(&va[i * 3]) != ArgMax3(&vb[i * 3]) ? 1 : 0;
  char buf[256];
  std::snprintf(buf, sizeof buf,
                "E1 hidden rows hipx vs hip: max |diff| %.3e (limit %.0e; "
                "largest |value| %.3f)",
                dh, kHiddenLimit, MaxAbs(a.hidden));
  Expect(dh <= kHiddenLimit, buf);
  std::snprintf(buf, sizeof buf,
                "E2 label logits hipx vs hip: max |diff| %.3e (limit %.0e)",
                dl, kLogitLimit);
  Expect(dl <= kLogitLimit, buf);
  Expect(argmax_diff == 0, "E2 label argmax equal on every case (" +
                               std::to_string(argmax_diff) + " differ)");
  std::printf("time  hip %.3f s, hipx %.3f s for %zu tokens\n", a.seconds,
              b.seconds, tokens);
  json::Value e12 = json::Value::object();
  e12["hidden_max_abs_diff"] = dh;
  e12["hidden_max_abs_value"] = MaxAbs(a.hidden);
  e12["label_logit_max_abs_diff"] = dl;
  e12["label_argmax_diffs"] = argmax_diff;
  e12["hip_seconds"] = a.seconds;
  e12["hipx_seconds"] = b.seconds;
  report["hipx_vs_hip"] = std::move(e12);

  // E3: exactness of hipx.
  {
    const std::size_t H = static_cast<std::size_t>(hipx->config().hidden);
    bool alone = true;
    for (std::size_t i = 0; i < n; ++i) {
      const Run one = Prefill(*hipx, {seqs[i]}, label_ids);
      const std::vector<float> h(
          b.hidden.begin() + static_cast<std::ptrdiff_t>(i * kKeepLast * H),
          b.hidden.begin() + static_cast<std::ptrdiff_t>((i + 1) * kKeepLast * H));
      const std::vector<float> l(
          b.labels.begin() + static_cast<std::ptrdiff_t>(i * kKeepLast * 3),
          b.labels.begin() + static_cast<std::ptrdiff_t>((i + 1) * kKeepLast * 3));
      alone = alone && one.ok && SameBits(one.hidden, h) && SameBits(one.labels, l);
    }
    Expect(alone, "E3 every case alone gives the batch's bits");

    std::vector<std::vector<std::int32_t>> rev(seqs.rbegin(), seqs.rend());
    const Run r = Prefill(*hipx, rev, label_ids);
    bool reversed = r.ok;
    for (std::size_t i = 0; i < n && reversed; ++i) {
      const std::size_t j = n - 1 - i;
      reversed = std::memcmp(&r.hidden[i * kKeepLast * H],
                             &b.hidden[j * kKeepLast * H],
                             kKeepLast * H * sizeof(float)) == 0;
    }
    Expect(reversed, "E3 the batch in reverse order gives the same bits");

    bool forward = true;
    for (std::size_t i = 0; i < n && forward; ++i) {
      const auto& q = seqs[i];
      const int len = static_cast<int>(q.size());
      std::vector<float> h(kKeepLast * H), h2(kKeepLast * H);
      auto st = hipx->NewState(len);
      const std::vector<int> keep = {len - 3, len - 2, len - 1};
      forward = hipx->Forward(*st, q, keep, h.data()) && st->length() == len;
      auto st2 = hipx->NewState(len);
      const std::vector<int> none;
      const std::vector<int> last = {0, 1, 2};
      forward = forward &&
                hipx->Forward(*st2, std::span(q).first(q.size() - 3), none,
                              nullptr) &&
                hipx->Forward(*st2, std::span(q).last(3), last, h2.data());
      const std::vector<float> want_h(
          b.hidden.begin() + static_cast<std::ptrdiff_t>(i * kKeepLast * H),
          b.hidden.begin() + static_cast<std::ptrdiff_t>((i + 1) * kKeepLast * H));
      forward = forward && SameBits(h, want_h) && SameBits(h2, want_h);
    }
    Expect(forward,
           "E3 Forward on a state (whole, and in two calls) gives "
           "PrefillLast's bits");

    std::vector<float> lg(n * kKeepLast * 3);
    hipx->Logits(b.hidden.data(), static_cast<int>(n * kKeepLast), label_ids,
                 lg.data());
    Expect(SameBits(lg, b.labels),
           "E3 the device label readout equals Logits() on the hidden rows");
    std::vector<float> full(static_cast<std::size_t>(hipx->config().vocab));
    hipx->Logits(b.hidden.data() + (kKeepLast - 1) * H, 1, {}, full.data());
    bool full_same = true;
    for (std::size_t c = 0; c < 3; ++c)
      full_same = full_same &&
                  full[static_cast<std::size_t>(label_ids[c])] == b.labels[(kKeepLast - 1) * 3 + c];
    Expect(full_same,
           "E3 whole-vocabulary Logits() gives the label rows' bits");

    hx::EngineOptions eo;
    eo.max_rows = 1;
    auto small = hx::Engine::Create(model, eo, &err);
    bool split = small != nullptr;
    if (split) {
      std::vector<std::vector<int>> keeps(n);
      std::vector<hx::SeqInput> in(n);
      for (std::size_t i = 0; i < n; ++i) {
        const int len = static_cast<int>(seqs[i].size());
        keeps[i] = {len - 3, len - 2, len - 1};
        in[i] = hx::SeqInput{seqs[i], keeps[i]};
      }
      std::vector<float> h(n * kKeepLast * H);
      split = small->Run(in, {}, h.data(), nullptr, {}, &err) ==
                  hx::Status::kOk &&
              SameBits(h, b.hidden);
    }
    Expect(split, "E3 one forward per sequence (max_rows 1) gives the same "
                  "bits" + (small ? std::string() : ": " + err));
    small.reset();

    const Run c = Prefill(*hipx, seqs, label_ids, [] { return true; });
    const Run again = Prefill(*hipx, seqs, label_ids);
    Expect(!c.ok && again.ok && SameBits(again.hidden, b.hidden) &&
               SameBits(again.labels, b.labels),
           "E3 a cancelled call returns false; the next gives the same bits");

    bool threw = false;
    try {
      std::vector<std::vector<std::int32_t>> bad = {seqs[0]};
      bad[0][1] = hipx->config().vocab;
      (void)Prefill(*hipx, bad, label_ids);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    const Run after = Prefill(*hipx, {seqs[0]}, label_ids);
    Expect(threw && after.ok &&
               std::memcmp(after.hidden.data(), b.hidden.data(),
                           kKeepLast * H * sizeof(float)) == 0,
           "E3 an out-of-range id throws invalid_argument; the backend still "
           "works");
  }

  // Informational: both against the CPU backend.
  if (with_cpu) {
    bb::BackboneOptions co;
    co.backend = bb::Backend::kCpu;
    auto cpu = bb::CreateBackbone(model, co, &err);
    if (!cpu) {
      std::printf("NOTE  cpu backend not loaded: %s\n", err.c_str());
    } else {
      const Run c = Prefill(*cpu, seqs, label_ids);
      const std::vector<float> vc = VerdictRows(c.labels, n);
      json::Value vs = json::Value::object();
      vs["hip_hidden_max_abs_diff"] = MaxAbsDiff(a.hidden, c.hidden);
      vs["hipx_hidden_max_abs_diff"] = MaxAbsDiff(b.hidden, c.hidden);
      vs["hip_label_logit_max_abs_diff"] = MaxAbsDiff(va, vc);
      vs["hipx_label_logit_max_abs_diff"] = MaxAbsDiff(vb, vc);
      vs["cpu_seconds"] = c.seconds;
      std::printf(
          "NOTE  vs cpu: hidden hip %.3e hipx %.3e; label logits hip %.3e "
          "hipx %.3e\n",
          MaxAbsDiff(a.hidden, c.hidden), MaxAbsDiff(b.hidden, c.hidden),
          MaxAbsDiff(va, vc), MaxAbsDiff(vb, vc));
      report["vs_cpu"] = std::move(vs);
    }
  }

  report["failures"] = failures;
  if (!out_path.empty()) {
    std::ofstream f(out_path);
    f << report.dump() << "\n";
  }
  std::printf("%s  hipx_equiv: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL",
              failures);
  return failures == 0 ? 0 : 1;
}
