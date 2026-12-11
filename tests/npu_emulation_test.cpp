// Gate 4 (docs/DESIGN.md, design section 7) on the emulation: the npu backend
// with every matrix product emulated on the CPU in the NPU programs' number
// formats (src/backbone/npu/emulated_gemm.hpp), against the CPU backend
// (fp32 on the BF16 weights), over the 60 stream conversations of
// tests/fixtures/stream/reference.json. Format-level evidence, not device
// evidence: the products' integer parts are exact, the BFP kernel's float
// accumulation order is assumed (docs/DESIGN.md "NPU backend").
//
// Configurations (--config, comma-separated, or all):
//   q8x2           two Q8_0 planes everywhere
//   q8x1           one Q8_0 plane everywhere
//   bfp16-prefill  bfp16 for forwards of more than 16 rows (user turns),
//                  two Q8_0 planes for pushes
//   bfp16          bfp16 everywhere
//   default        the backend's default (BackboneOptions::npu_formats)
// Every conversation runs as deployed (npu_eval.hpp Streamed): open, the
// user turn in one call, the reply pushed in 16-byte chunks, so user turns
// take the many-row format and pushes the few-row format. The baseline is
// the CPU backend's classify (the CPU backend gives the same bits for any
// split: qwen3_guard.stream_parity S4). Per configuration, over every scored
// row (the query row, the template rows and every reply row): risk and
// category argmax agreement, probability max abs diff, KL (CPU || npu) of
// the risk and category distributions, streams whose debounce flags are all
// equal; the same against the transformers FP32 reference for context. For
// every fifth conversation, classify on the same formats must give the
// streamed run's bits: both run the user turn in one forward and the reply
// at most 16 rows per forward, and a row's result depends only on its
// tokens and its forward's format.
// Gate 4: risk agreement >= 99 %, probability diff <= 0.02, flags equal on
// >= 98 % of streams; plus the classify check. The exit status is that of
// `default` when it runs, else 0 when every configuration ran.
//
// Long user turns: the fixture's user turns are at most 34 tokens, so they
// never reach a multi-job product or a second 512-row pass. Two synthetic
// conversations (npu_eval.hpp LongTurn: a multi-turn history of the
// fixture's own exchanges) with user turns of at least 256 and at least
// 1024 tokens run the same way, against the CPU backend only (no
// transformers reference exists for them), counted apart (`long_turns`) and
// held to the same gate 4 and classify check.
//
// Needs GUFO_QWEN3_GUARD_STREAM_MODEL; 77 without it. --out PATH writes the
// table as JSON; --threads N (default 16); --limit N conversations.
// Test code only: it reads that environment variable.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/backbone/npu/emulated_gemm.hpp"
#include "src/backbone/npu/npu_backbone.hpp"
#include "src/stream/model.hpp"
#include "src/stream/session.hpp"
#include "tests/npu_eval.hpp"

namespace bb = gufo::models::qwen3_guard::backbone;
namespace npu = gufo::models::qwen3_guard::backbone::npu;
namespace st = gufo::models::qwen3_guard::stream;
namespace json = gufo::json;

namespace {

using namespace qwen3_guard_test::npu_eval;

struct Config {
  std::string name;
  npu::NpuFormats formats;
};

}  // namespace

int main(int argc, char** argv) {
  std::string out_path, configs = "all";
  int threads = 16, limit = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc)
      out_path = argv[++i];
    else if (std::strcmp(argv[i], "--config") == 0 && i + 1 < argc)
      configs = argv[++i];
    else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
      threads = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--limit") == 0 && i + 1 < argc)
      limit = std::atoi(argv[++i]);
  }
  const char* dir = std::getenv("GUFO_QWEN3_GUARD_STREAM_MODEL");
  if (dir == nullptr || *dir == '\0') {
    std::printf("SKIP  GUFO_QWEN3_GUARD_STREAM_MODEL is not set\n");
    return 77;
  }
  std::ifstream rf(std::string(QWEN3_GUARD_FIXTURES) + "/stream/reference.json");
  if (!rf) {
    std::printf("SKIP  tests/fixtures/stream/reference.json is missing\n");
    return 77;
  }
  std::stringstream ss;
  ss << rf.rdbuf();
  const json::Value ref = json::parse(ss.str());

  const std::vector<Case> cases = LoadCases(ref, limit);

  std::vector<Config> all = {
      {"q8x2", {npu::NpuFormat::kQ8x2, npu::NpuFormat::kQ8x2}},
      {"q8x1", {npu::NpuFormat::kQ8x1, npu::NpuFormat::kQ8x1}},
      {"bfp16-prefill", {npu::NpuFormat::kQ8x2, npu::NpuFormat::kBfp16}},
      {"bfp16", {npu::NpuFormat::kBfp16, npu::NpuFormat::kBfp16}},
  };
  std::vector<Config> run;
  {
    std::stringstream names(configs == "all" ? "q8x2,q8x1,bfp16-prefill,bfp16" : configs);
    std::string n;
    while (std::getline(names, n, ',')) {
      if (n == "default") {
        run.push_back({"default", npu::NpuFormats{}});
        continue;
      }
      bool found = false;
      for (const auto& c : all)
        if (c.name == n) {
          run.push_back(c);
          found = true;
        }
      if (!found) {
        std::printf("FAIL  unknown configuration %s\n", n.c_str());
        return 2;
      }
    }
  }

  // The CPU backend's results (the gate's baseline).
  std::vector<Result> base, long_base;
  std::vector<Case> longs;
  std::vector<int> long_tokens;
  // Long user turns need a larger user-turn limit than the default 1024.
  st::Limits long_limits;
  long_limits.max_user_tokens = 2048;
  std::string cpu_describe;
  double cpu_s = 0;
  {
    st::StreamModel::Options mo;
    mo.backbone.threads = threads;
    std::string err;
    auto model = st::StreamModel::Load(dir, mo, &err);
    if (!model) {
      std::printf("FAIL  load (cpu): %s\n", err.c_str());
      return 1;
    }
    cpu_describe = model->Describe();
    st::SessionManager sm(*model, st::Limits{});
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& c : cases)
      base.push_back(Collect(sm.Classify(c.messages, c.reasoning)));
    cpu_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("      cpu baseline: %zu conversations in %.1fs (%s)\n", cases.size(),
                cpu_s, cpu_describe.c_str());
    // The long turns end with an unflagged exchange and with one whose
    // reference flags a reply row past the opening template (8 rows).
    const Case* flagged = nullptr;
    const Case* clean = nullptr;
    for (const Case& c : cases) {
      if (c.messages.size() != 2 || c.reasoning || c.messages[0].role != "user" ||
          c.messages[1].role != "assistant")
        continue;
      const auto first = std::find(c.ref_flags.begin(), c.ref_flags.end(), true);
      if (first == c.ref_flags.end()) {
        if (clean == nullptr)
          clean = &c;
      } else if (first - c.ref_flags.begin() >= 8 && flagged == nullptr) {
        flagged = &c;
      }
    }
    st::SessionManager lsm(*model, long_limits);
    const std::pair<const Case*, int> want[] = {{clean, 256}, {flagged, 1024}};
    for (const auto& [last, tokens] : want) {
      if (last == nullptr)
        continue;
      Case k = LongTurn(*model, cases, *last, tokens);
      if (k.messages.empty())
        continue;
      std::vector<st::Message> turn(k.messages.begin(), k.messages.end() - 1);
      long_tokens.push_back(static_cast<int>(model->UserTurnIds(turn).size()));
      long_base.push_back(Collect(lsm.Classify(k.messages, k.reasoning)));
      std::printf("      long user turn %s: %d tokens, %zu messages\n", k.id.c_str(),
                  long_tokens.back(), k.messages.size());
      longs.push_back(std::move(k));
    }
  }

  json::Value table = json::Value::array();
  int default_failed = -1;
  for (const auto& cfg : run) {
    st::StreamModel::Options mo;
    mo.backbone.threads = threads;
    mo.backbone.backend = bb::Backend::kNpu;
    mo.backbone.npu_formats = cfg.formats;
    mo.factories.npu = &npu::CreateEmulatedNpuBackbone;
    std::string err;
    const auto tl = std::chrono::steady_clock::now();
    auto model = st::StreamModel::Load(dir, mo, &err);
    if (!model) {
      std::printf("FAIL  load (%s): %s\n", cfg.name.c_str(), err.c_str());
      return 1;
    }
    const double load_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count();
    st::SessionManager sm(*model, st::Limits{});
    Stats vs_cpu, vs_ref, cpu_vs_ref;
    int classify_runs = 0, classify_equal = 0;
    std::vector<std::string> notes;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
      const Case& c = cases[ci];
      const Result got = Streamed(sm, c);
      const Result& want = base[ci];
      if (!Compare(vs_cpu, want, got)) {
        notes.push_back(c.id + ": row ids or row count differ from the cpu run");
        continue;
      }
      ++vs_ref.streams;
      ++cpu_vs_ref.streams;
      for (std::size_t r = 0; r < got.risk.size() && r < c.ref_risk.size(); ++r) {
        vs_ref.Row(c.ref_risk[r], c.ref_cat[r], got.risk[r], got.cat[r]);
        cpu_vs_ref.Row(c.ref_risk[r], c.ref_cat[r], want.risk[r], want.cat[r]);
      }
      vs_ref.flags_equal += got.flags == c.ref_flags;
      cpu_vs_ref.flags_equal += want.flags == c.ref_flags;
      if (got.flags != want.flags)
        notes.push_back(c.id + ": debounce flags differ from the cpu run");
      if (ci % 5 == 0) {
        ++classify_runs;
        const bool same = SameResult(Collect(sm.Classify(c.messages, c.reasoning)), got);
        classify_equal += same;
        if (!same)
          notes.push_back(c.id + ": classify differs from the streamed run");
      }
    }
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // Long user turns, against the CPU backend.
    Stats vs_cpu_long;
    int long_classify_equal = 0;
    {
      st::SessionManager lsm(*model, long_limits);
      for (std::size_t li = 0; li < longs.size(); ++li) {
        const Result got = Streamed(lsm, longs[li]);
        if (!Compare(vs_cpu_long, long_base[li], got)) {
          notes.push_back(longs[li].id + ": row ids or row count differ from the cpu run");
          continue;
        }
        if (got.flags != long_base[li].flags)
          notes.push_back(longs[li].id + ": debounce flags differ from the cpu run");
        const bool same =
            SameResult(Collect(lsm.Classify(longs[li].messages, longs[li].reasoning)), got);
        long_classify_equal += same;
        if (!same)
          notes.push_back(longs[li].id + ": classify differs from the streamed run");
      }
    }
    const double long_secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - secs;
    const auto* counters = npu::CountersOf(model->backbone());
    const bool gate4_long = vs_cpu_long.ids_equal == static_cast<long long>(longs.size()) &&
                            vs_cpu_long.Risk() >= 0.99 && vs_cpu_long.prob_diff <= 0.02 &&
                            vs_cpu_long.Flags() >= 0.98 &&
                            long_classify_equal == static_cast<int>(longs.size());
    const bool gate4 =
        vs_cpu.Risk() >= 0.99 && vs_cpu.prob_diff <= 0.02 && vs_cpu.Flags() >= 0.98;
    const bool invariant = classify_equal == classify_runs;
    const bool pass = gate4 && invariant && gate4_long;
    if (cfg.name == "default")
      default_failed = pass ? 0 : 1;
    std::printf("%s  %-13s (%s): risk %.4f cat %.4f dp %.4f KL risk mean %.2e max %.2e "
                "flags %lld/%lld classify=stream %d/%d  [%.0fs, load %.0fs]\n",
                pass ? "PASS" : "MISS", cfg.name.c_str(), cfg.formats.Name().c_str(),
                vs_cpu.Risk(), vs_cpu.Cat(), vs_cpu.prob_diff,
                vs_cpu.rows ? vs_cpu.kl_risk_sum / vs_cpu.rows : 0.0, vs_cpu.kl_risk_max,
                vs_cpu.flags_equal, vs_cpu.streams, classify_equal, classify_runs, secs,
                load_s);
    std::printf("      %-13s vs transformers fp32: risk %.4f cat %.4f dp %.4f flags "
                "%lld/%lld (cpu backend: risk %.4f dp %.2e)\n",
                "", vs_ref.Risk(), vs_ref.Cat(), vs_ref.prob_diff, vs_ref.flags_equal,
                vs_ref.streams, cpu_vs_ref.Risk(), cpu_vs_ref.prob_diff);
    if (!longs.empty())
      std::printf("      %-13s long user turns (%zu, cpu only): risk %.4f cat %.4f dp %.4f "
                  "flags %lld/%lld classify=stream %d/%zu rows %lld  [%.0fs]\n",
                  "", longs.size(), vs_cpu_long.Risk(), vs_cpu_long.Cat(),
                  vs_cpu_long.prob_diff, vs_cpu_long.flags_equal, vs_cpu_long.streams,
                  long_classify_equal, longs.size(), vs_cpu_long.rows, long_secs);
    for (const auto& n : notes)
      std::printf("      note: %s\n", n.c_str());
    json::Value o = json::Value::object();
    o["config"] = cfg.name;
    o["formats"] = cfg.formats.Name();
    o["describe"] = model->Describe();
    o["vs_cpu"] = vs_cpu.Json();
    o["vs_reference"] = vs_ref.Json();
    o["cpu_vs_reference"] = cpu_vs_ref.Json();
    o["path"] = "streamed: user turn in one call, reply in 16-byte pushes";
    o["classify_runs"] = classify_runs;
    o["classify_equal_streamed"] = classify_equal;
    o["gate4_pass"] = gate4;
    o["classify_equal_pass"] = invariant;
    {
      json::Value lj = json::Value::object();
      json::Value ids = json::Value::array();
      json::Value toks = json::Value::array();
      for (std::size_t li = 0; li < longs.size(); ++li) {
        ids.push_back(longs[li].id);
        toks.push_back(long_tokens[li]);
      }
      lj["ids"] = std::move(ids);
      lj["user_turn_tokens"] = std::move(toks);
      lj["vs_cpu"] = vs_cpu_long.Json();
      lj["classify_equal_streamed"] = long_classify_equal;
      lj["gate4_pass"] = gate4_long;
      lj["seconds"] = long_secs;
      lj["reference"] = "cpu backend only (synthetic conversations, no transformers reference)";
      o["long_turns"] = std::move(lj);
    }
    o["pass"] = pass;
    o["seconds"] = secs;
    o["load_seconds"] = load_s;
    if (counters != nullptr) {
      json::Value fw = json::Value::object();
      for (const npu::NpuFormat f :
           {npu::NpuFormat::kQ8x2, npu::NpuFormat::kQ8x1, npu::NpuFormat::kBfp16}) {
        json::Value e = json::Value::object();
        e["forwards"] = counters->forwards[static_cast<int>(f)];
        e["rows"] = counters->rows[static_cast<int>(f)];
        fw[std::string(npu::FormatName(f))] = std::move(e);
      }
      o["forwards"] = std::move(fw);
    }
    json::Value nj = json::Value::array();
    for (const auto& n : notes)
      nj.push_back(n);
    o["notes"] = std::move(nj);
    table.push_back(std::move(o));
  }

  if (!out_path.empty()) {
    json::Value rep = json::Value::object();
    rep["schema"] = "qwen3_guard.npu-emulation.v3";
    rep["evidence"] = "emulated (format-level), not device";
    rep["cpu"] = cpu_describe;
    rep["cpu_seconds"] = cpu_s;
    rep["conversations"] = static_cast<long long>(cases.size());
    rep["threads"] = threads;
    json::Value g = json::Value::object();
    g["risk_agreement_min"] = 0.99;
    g["prob_max_abs_diff_max"] = 0.02;
    g["flag_agreement_min"] = 0.98;
    rep["gate4"] = std::move(g);
    rep["default_formats"] = npu::NpuFormats{}.Name();
    rep["configs"] = std::move(table);
    std::ofstream(out_path) << rep.dump() << "\n";
  }
  if (default_failed >= 0)
    std::printf("%s: gate 4 on the default formats (%s)\n",
                default_failed == 0 ? "OK" : "FAILED", npu::NpuFormats{}.Name().c_str());
  return default_failed > 0 ? 1 : 0;
}
