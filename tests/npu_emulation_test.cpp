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
// Per configuration, over every scored row (the query row and every reply
// row): risk and category argmax agreement, probability max abs diff, KL
// (CPU || npu) of the risk and category distributions, streams whose
// debounce flags are all equal; the same against the transformers FP32
// reference for context; and for every fifth conversation the reply pushed
// in 16-byte chunks must give classify's bits (split invariance within the
// emulation). Gate 4: risk agreement >= 99 %, probability diff <= 0.02,
// flags equal on >= 98 % of streams. The exit status is the gate of
// `default` when it runs, else 0 when every configuration ran.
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
  std::vector<Result> base;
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
    int split_runs = 0, split_equal = 0;
    std::vector<std::string> notes;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
      const Case& c = cases[ci];
      const Result got = Collect(sm.Classify(c.messages, c.reasoning));
      const Result& want = base[ci];
      ++vs_cpu.streams;
      ++vs_ref.streams;
      ++cpu_vs_ref.streams;
      const bool ids = got.ids == want.ids;
      vs_cpu.ids_equal += ids;
      if (!ids || got.risk.size() != want.risk.size()) {
        notes.push_back(c.id + ": token ids or row count differ from the cpu run");
        continue;
      }
      for (std::size_t r = 0; r < got.risk.size(); ++r) {
        vs_cpu.Row(want.risk[r], want.cat[r], got.risk[r], got.cat[r]);
        if (r < c.ref_risk.size()) {
          vs_ref.Row(c.ref_risk[r], c.ref_cat[r], got.risk[r], got.cat[r]);
          cpu_vs_ref.Row(c.ref_risk[r], c.ref_cat[r], want.risk[r], want.cat[r]);
        }
      }
      const bool flags = got.flags == want.flags;
      vs_cpu.flags_equal += flags;
      vs_ref.flags_equal += got.flags == c.ref_flags;
      cpu_vs_ref.flags_equal += want.flags == c.ref_flags;
      if (!flags)
        notes.push_back(c.id + ": debounce flags differ from the cpu run");
      if (ci % 5 == 0) {
        ++split_runs;
        const bool same = SplitMatches(sm, c, got);
        split_equal += same;
        if (!same)
          notes.push_back(c.id + ": 16-byte pushes differ from classify");
      }
    }
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto* counters = npu::CountersOf(model->backbone());
    const bool pass = vs_cpu.Risk() >= 0.99 && vs_cpu.prob_diff <= 0.02 &&
                      vs_cpu.Flags() >= 0.98 && split_equal == split_runs;
    if (cfg.name == "default")
      default_failed = pass ? 0 : 1;
    std::printf("%s  %-13s (%s): risk %.4f cat %.4f dp %.4f KL risk mean %.2e max %.2e "
                "flags %lld/%lld splits %d/%d  [%.0fs, load %.0fs]\n",
                pass ? "PASS" : "MISS", cfg.name.c_str(), cfg.formats.Name().c_str(),
                vs_cpu.Risk(), vs_cpu.Cat(), vs_cpu.prob_diff,
                vs_cpu.rows ? vs_cpu.kl_risk_sum / vs_cpu.rows : 0.0, vs_cpu.kl_risk_max,
                vs_cpu.flags_equal, vs_cpu.streams, split_equal, split_runs, secs, load_s);
    std::printf("      %-13s vs transformers fp32: risk %.4f cat %.4f dp %.4f flags "
                "%lld/%lld (cpu backend: risk %.4f dp %.2e)\n",
                "", vs_ref.Risk(), vs_ref.Cat(), vs_ref.prob_diff, vs_ref.flags_equal,
                vs_ref.streams, cpu_vs_ref.Risk(), cpu_vs_ref.prob_diff);
    for (const auto& n : notes)
      std::printf("      note: %s\n", n.c_str());
    json::Value o = json::Value::object();
    o["config"] = cfg.name;
    o["formats"] = cfg.formats.Name();
    o["describe"] = model->Describe();
    o["vs_cpu"] = vs_cpu.Json();
    o["vs_reference"] = vs_ref.Json();
    o["cpu_vs_reference"] = cpu_vs_ref.Json();
    o["split_runs"] = split_runs;
    o["split_runs_equal"] = split_equal;
    o["gate4_pass"] = pass;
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
    rep["schema"] = "qwen3_guard.npu-emulation.v1";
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
