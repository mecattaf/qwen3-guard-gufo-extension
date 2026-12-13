// NPU lane only (docs/HARDWARE.md; labels npu;xdna): Qwen3Guard-Stream-0.6B
// on the XDNA NPU. First run on 2026-12-13: 0 failures on the 60
// conversations (docs/STATUS.md "NPU runs"). Skips with 77 when
// gufo::npu::ProbeDevices() finds no NPU or GUFO_QWEN3_GUARD_STREAM_MODEL is
// not set.
//   1. One-layer numerics: layer 0's four products in q8x2, q8x1 and bfp16
//      on the device against the emulation (EmulatedGemm) and exact fp32,
//      for 1, 7, 16 and 200 rows. Gates: Q8 formats bit-identical to the
//      emulation (the integer parts are exact; the host's unpack is the
//      emulation's); bfp16 within 2 bf16 units of the emulation (its float
//      accumulation order is assumed).
//   2. Stream parity: the 60 conversations through the device backbone in the
//      default formats, as deployed (the user turn in one call, the reply in
//      16-byte pushes), against the CPU backend (gate 4: risk agreement >= 99 %,
//      probability diff <= 0.02, flags equal on >= 98 % of streams) and
//      against the emulation of the same formats (reported).
//   3. Chunk latency: a long reply pushed in 16-byte chunks with 1 stream and
//      with 4 streams pushing concurrently; p50/p95 per push (reported, not
//      gated: design gate 6).
//   4. K/V residency and replay: 4 interleaved streams give each stream's
//      sequential bits; `replay` of a stream gives classify's bits.
//   5. User-turn latency: synthetic user turns of at least 256, 512 and 1024
//      tokens (npu_eval.hpp LongTurn), the time of one `user` call each, two
//      runs (reported, not gated; docs/HARDWARE.md has the expectation from
//      gufo's published Q8Gemm figures).
// --out PATH writes the numbers as JSON; --threads N (default 16); --limit N
// conversations. Test code only: it reads that environment variable.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/npu/device_gemm.hpp"
#include "src/backbone/npu/emulated_gemm.hpp"
#include "src/backbone/npu/plan.hpp"
#include "src/backbone/tensor_file.hpp"
#include "src/stream/model.hpp"
#include "src/stream/session.hpp"
#include "tests/npu_eval.hpp"
#include "tests/stream_fixture.hpp"

namespace bb = gufo::models::qwen3_guard::backbone;
namespace npu = gufo::models::qwen3_guard::backbone::npu;
namespace st = gufo::models::qwen3_guard::stream;
namespace json = gufo::json;
using namespace qwen3_guard_test::npu_eval;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

double Bf16Ulp(float v) {
  if (v == 0.0F)
    return std::ldexp(1.0, -133);
  int e = 0;
  (void)std::frexp(v, &e);
  return std::ldexp(1.0, e - 8);
}

json::Value Layer0(const std::string& dir, const bb::Config& cfg, int threads) {
  json::Value out = json::Value::array();
  std::string err;
  auto device = npu::OpenDeviceGemm(cfg, threads, &err);
  Expect(device != nullptr, "the NPU and both programs open" + (device ? "" : ": " + err));
  if (!device)
    return out;
  auto tf = bb::TensorFile::Open(dir + "/model.safetensors", &err);
  if (!tf) {
    Expect(false, "safetensors: " + err);
    return out;
  }
  using U = std::uint64_t;
  const U H = U(cfg.hidden), I = U(cfg.inter), QW = U(cfg.heads * cfg.head_dim),
          KW = U(cfg.kv_heads * cfg.head_dim);
  auto stack = [&](std::vector<std::pair<std::string, std::vector<U>>> parts) {
    std::vector<std::uint16_t> w;
    for (const auto& [n, s] : parts) {
      const auto t = tf->ReadBf16(n, s);
      w.insert(w.end(), t.begin(), t.end());
    }
    return w;
  };
  const std::string p = "model.layers.0.";
  struct P {
    std::string name;
    int n, k;
    std::vector<std::uint16_t> w;
  };
  std::vector<P> products = {
      {"qkv", int(QW + 2 * KW), int(H),
       stack({{p + "self_attn.q_proj.weight", {QW, H}},
              {p + "self_attn.k_proj.weight", {KW, H}},
              {p + "self_attn.v_proj.weight", {KW, H}}})},
      {"o", int(H), int(QW), stack({{p + "self_attn.o_proj.weight", {H, QW}}})},
      {"gate_up", int(2 * I), int(H),
       stack({{p + "mlp.gate_proj.weight", {I, H}}, {p + "mlp.up_proj.weight", {I, H}}})},
      {"down", int(H), int(I), stack({{p + "mlp.down_proj.weight", {H, I}}})},
  };
  npu::EmulatedGemm emu(threads);
  qwen3_guard_test::Rng rng{42};
  bool q8_exact = true, bfp_close = true;
  for (const auto& pr : products) {
    for (const npu::NpuFormat f :
         {npu::NpuFormat::kQ8x2, npu::NpuFormat::kQ8x1, npu::NpuFormat::kBfp16}) {
      // A device error (a program that refuses a shape, a full arena) is a
      // result of this part, not the end of the run: it is reported and
      // counted, and the later parts still run.
      const bool q8 = f != npu::NpuFormat::kBfp16;
      auto device_error = [&](int rows, const char* what) {
        std::printf("      %-7s %-5s rows %3d: device error: %s\n", pr.name.c_str(),
                    std::string(npu::FormatName(f)).c_str(), rows, what);
        json::Value o = json::Value::object();
        o["product"] = pr.name;
        o["format"] = std::string(npu::FormatName(f));
        o["rows"] = rows;
        o["device_error"] = std::string(what);
        out.push_back(std::move(o));
        if (q8)
          q8_exact = false;
        else
          bfp_close = false;
      };
      int id_d = -1;
      try {
        id_d = device->Upload(f, pr.n, pr.k, pr.w.data());
      } catch (const std::exception& e) {
        device_error(0, e.what());
        continue;
      }
      const int id_e = emu.Upload(f, pr.n, pr.k, pr.w.data());
      for (const int rows : {1, 7, 16, 200}) {
        std::vector<float> x(static_cast<std::size_t>(rows) * pr.k);
        for (auto& v : x)
          v = static_cast<float>(rng.Next() * 2.0);
        std::vector<float> yd(static_cast<std::size_t>(rows) * pr.n),
            ye(yd.size());
        const auto t0 = std::chrono::steady_clock::now();
        try {
          device->Run(id_d, x.data(), rows, yd.data());
        } catch (const std::exception& e) {
          device_error(rows, e.what());
          continue;
        }
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                .count();
        emu.Run(id_e, x.data(), rows, ye.data());
        double maxd = 0, ulps = 0;
        long long differ = 0;
        for (std::size_t i = 0; i < yd.size(); ++i) {
          const double d = std::fabs(double(yd[i]) - double(ye[i]));
          maxd = std::max(maxd, d);
          differ += yd[i] != ye[i];
          ulps = std::max(ulps, d / Bf16Ulp(ye[i]));
        }
        if (f == npu::NpuFormat::kBfp16)
          bfp_close = bfp_close && ulps <= 2.0;
        else
          q8_exact = q8_exact && differ == 0;
        json::Value o = json::Value::object();
        o["product"] = pr.name;
        o["format"] = std::string(npu::FormatName(f));
        o["rows"] = rows;
        o["max_abs_diff_vs_emulation"] = maxd;
        o["outputs_differing"] = differ;
        o["max_bf16_ulps"] = ulps;
        o["device_microseconds"] = us;
        std::printf("      %-7s %-5s rows %3d: max |device - emulation| %.3g (%lld differ, "
                    "%.2f bf16 ulps), %.0f us\n",
                    pr.name.c_str(), std::string(npu::FormatName(f)).c_str(), rows, maxd,
                    differ, ulps, us);
        out.push_back(std::move(o));
      }
    }
  }
  Expect(q8_exact, "layer 0, Q8 formats: the device gives the emulation's bits");
  Expect(bfp_close, "layer 0, bfp16: within 2 bf16 units of the emulation");
  return out;
}

double Percentile(std::vector<double> v, double q) {
  if (v.empty())
    return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<std::size_t>(q * double(v.size())))];
}

}  // namespace

int Main(int argc, char** argv) {
  std::string out_path;
  int threads = 16, limit = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc)
      out_path = argv[++i];
    else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
      threads = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--limit") == 0 && i + 1 < argc)
      limit = std::atoi(argv[++i]);
  }
  if (npu::UsableNpuDevices() <= 0) {
    std::printf("SKIP  no XDNA NPU (gufo::npu::ProbeDevices)\n");
    return 77;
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
  const std::vector<Case> cases = LoadCases(json::parse(ss.str()), limit);
  bb::Config cfg;
  std::string err;
  if (!bb::ReadConfig(dir, &cfg, &err)) {
    std::printf("FAIL  config: %s\n", err.c_str());
    return 1;
  }
  json::Value rep = json::Value::object();
  rep["schema"] = "qwen3_guard.npu-device.v1";
  rep["evidence"] = "device";

  // 1. One layer.
  rep["layer0"] = Layer0(dir, cfg, threads);

  // 2. Stream parity: cpu, emulation, device.
  auto load = [&](bool on_npu, bool emulated) {
    st::StreamModel::Options mo;
    mo.backbone.threads = threads;
    if (on_npu) {
      mo.backbone.backend = bb::Backend::kNpu;
      mo.factories.npu = emulated ? &npu::CreateEmulatedNpuBackbone
                                  : &npu::CreateDeviceNpuBackbone;
      mo.factories.npu_devices = emulated ? nullptr : &npu::UsableNpuDevices;
    }
    std::string e;
    auto m = st::StreamModel::Load(dir, mo, &e);
    if (!m)
      std::printf("      load failed: %s\n", e.c_str());
    return m;
  };
  std::vector<Result> cpu, emu;
  {
    auto m = load(false, false);
    if (!m)
      return 1;
    st::SessionManager sm(*m, st::Limits{});
    for (const auto& c : cases)
      cpu.push_back(Collect(sm.Classify(c.messages, c.reasoning)));  // split-invariant
  }
  {
    auto m = load(true, true);
    if (!m)
      return 1;
    st::SessionManager sm(*m, st::Limits{});
    for (const auto& c : cases)
      emu.push_back(Streamed(sm, c));
  }
  auto model = load(true, false);
  Expect(model != nullptr, "the Stream model loads on the device backbone");
  if (!model)
    return 1;
  st::SessionManager sm(*model, st::Limits{});
  Stats vs_cpu, vs_emu;
  std::vector<Result> dev;
  const auto t0 = std::chrono::steady_clock::now();
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    // As deployed: the user turn in one call, the reply in 16-byte pushes.
    const Result got = Streamed(sm, cases[ci]);
    (void)Compare(vs_cpu, cpu[ci], got);
    (void)Compare(vs_emu, emu[ci], got);
    dev.push_back(got);
  }
  const double parity_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("      device vs cpu: risk %.4f cat %.4f dp %.4f KL risk mean %.2e flags "
              "%lld/%lld (%.1fs)\n",
              vs_cpu.Risk(), vs_cpu.Cat(), vs_cpu.prob_diff,
              vs_cpu.rows ? vs_cpu.kl_risk_sum / vs_cpu.rows : 0.0, vs_cpu.flags_equal,
              vs_cpu.streams, parity_s);
  std::printf("      device vs emulation: risk %.4f dp %.3g flags %lld/%lld\n", vs_emu.Risk(),
              vs_emu.prob_diff, vs_emu.flags_equal, vs_emu.streams);
  Expect(vs_cpu.Risk() >= 0.99 && vs_cpu.prob_diff <= 0.02 && vs_cpu.Flags() >= 0.98,
         "gate 4 on the device: risk >= 99 %, prob diff <= 0.02, flags >= 98 % of streams");
  rep["vs_cpu"] = vs_cpu.Json();
  rep["vs_emulation"] = vs_emu.Json();
  rep["parity_seconds"] = parity_s;

  // 3. Chunk latency, 1 and 4 streams (the longest replies).
  // Conversations with a reply and no reasoning, longest reply first.
  std::vector<std::size_t> order;
  for (std::size_t i = 0; i < cases.size(); ++i)
    if (!cases[i].reasoning && cases[i].messages.back().role == "assistant")
      order.push_back(i);
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return cases[a].messages.back().content.size() > cases[b].messages.back().content.size();
  });
  json::Value lat = json::Value::object();
  for (const int streams : {1, 4}) {
    std::vector<double> ms;
    std::mutex mu;
    auto run = [&](const Case& c) {
      std::vector<st::Message> turn(c.messages.begin(), c.messages.end() - 1);
      const std::string sid = sm.Open("", false);
      (void)sm.User(sid, turn);
      std::vector<double> mine;
      for (const auto& ch : SplitBytes(c.messages.back().content, 16)) {
        const auto a = std::chrono::steady_clock::now();
        (void)sm.Push(sid, ch, st::Channel::kContent, false);
        mine.push_back(std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - a)
                           .count());
      }
      (void)sm.Close(sid);
      std::lock_guard lock(mu);
      ms.insert(ms.end(), mine.begin(), mine.end());
    };
    std::vector<std::thread> th;
    for (int s = 0; s < streams && s < static_cast<int>(order.size()); ++s)
      th.emplace_back(run, std::cref(cases[order[static_cast<std::size_t>(s)]]));
    for (auto& t : th)
      t.join();
    json::Value o = json::Value::object();
    o["pushes"] = static_cast<long long>(ms.size());
    o["p50_ms"] = Percentile(ms, 0.5);
    o["p95_ms"] = Percentile(ms, 0.95);
    o["max_ms"] = Percentile(ms, 1.0);
    std::printf("      %d stream(s): %zu pushes of 16 bytes, p50 %.1f ms, p95 %.1f ms\n",
                streams, ms.size(), Percentile(ms, 0.5), Percentile(ms, 0.95));
    lat[std::to_string(streams)] = std::move(o);
  }
  rep["push_latency"] = std::move(lat);

  // 4. Interleaved streams and replay.
  {
    const std::size_t n = std::min<std::size_t>(4, order.size());
    std::vector<std::string> ids;
    std::vector<std::vector<st::Row>> rows(n);
    std::vector<std::vector<std::string>> chunks(n);
    for (std::size_t s = 0; s < n; ++s) {
      const Case& c = cases[order[s]];
      std::vector<st::Message> turn(c.messages.begin(), c.messages.end() - 1);
      ids.push_back(sm.Open("", false));
      rows[s] = sm.User(ids[s], turn).rows;
      chunks[s] = SplitBytes(c.messages.back().content, 16);
    }
    for (std::size_t i = 0;; ++i) {
      bool any = false;
      for (std::size_t s = 0; s < n; ++s)
        if (i < chunks[s].size()) {
          const auto p = sm.Push(ids[s], chunks[s][i], st::Channel::kContent, false);
          rows[s].insert(rows[s].end(), p.rows.begin(), p.rows.end());
          any = true;
        }
      if (!any)
        break;
    }
    bool same = true;
    for (std::size_t s = 0; s < n; ++s) {
      const auto p = sm.Push(ids[s], "", st::Channel::kContent, true);
      rows[s].insert(rows[s].end(), p.rows.begin(), p.rows.end());
      (void)sm.Close(ids[s]);
      const Result& want = dev[order[s]];
      same = same && rows[s].size() + 1 == want.risk.size();
      for (std::size_t r = 0; same && r < rows[s].size(); ++r)
        same = SameBits(rows[s][r].out.risk_logits, want.risk[r + 1]) &&
               rows[s][r].flag == want.flags[r];
    }
    Expect(same, "4 interleaved streams: each stream's bits when it ran alone (host K/V "
                 "per stream, nothing evicted)");
    // Replay sends the reply in one call, as classify does (its rows at most
    // 16 per forward, like pushes), so it is compared with classify.
    const Case& c = cases[order[0]];
    std::vector<st::Message> turn(c.messages.begin(), c.messages.end() - 1);
    const Result cls = Collect(sm.Classify(c.messages, c.reasoning));
    const st::Conversation rp =
        sm.Replay("", turn, "", c.messages.back().content, false, true);
    const Result r = Collect(rp);
    bool rsame = r.risk.size() == cls.risk.size();
    for (std::size_t i = 0; rsame && i < r.risk.size(); ++i)
      rsame = SameBits(r.risk[i], cls.risk[i]) && SameBits(r.cat[i], cls.cat[i]);
    Expect(rsame, "replay of a stream: classify's bits");
    if (!rp.stream_id.empty())
      (void)sm.Close(rp.stream_id);
  }

  // 5. User-turn latency (the many-row forward: multi-job products and,
  //    above 512 rows, several passes).
  {
    const Case* last = nullptr;
    for (const Case& c : cases)
      if (c.messages.size() == 2 && !c.reasoning && c.messages[0].role == "user" &&
          c.messages[1].role == "assistant") {
        last = &c;
        break;
      }
    st::Limits long_limits;
    long_limits.max_user_tokens = 2048;
    st::SessionManager lsm(*model, long_limits);
    json::Value ut = json::Value::array();
    for (const int target : {256, 512, 1024}) {
      if (last == nullptr)
        break;
      const Case k = LongTurn(*model, cases, *last, target);
      if (k.messages.empty())
        break;
      std::vector<st::Message> turn(k.messages.begin(), k.messages.end() - 1);
      const int tokens = static_cast<int>(model->UserTurnIds(turn).size());
      std::vector<double> ms;
      for (int run = 0; run < 2; ++run) {
        const std::string sid = lsm.Open("", false);
        const auto a = std::chrono::steady_clock::now();
        (void)lsm.User(sid, turn);
        ms.push_back(std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - a)
                         .count());
        (void)lsm.Close(sid);
      }
      json::Value o = json::Value::object();
      o["min_tokens"] = target;
      o["user_turn_tokens"] = tokens;
      o["first_ms"] = ms[0];
      o["second_ms"] = ms[1];
      std::printf("      user turn of %d tokens: %.0f ms, then %.0f ms\n", tokens, ms[0],
                  ms[1]);
      ut.push_back(std::move(o));
    }
    rep["user_turn_latency"] = std::move(ut);
  }

  if (!out_path.empty())
    std::ofstream(out_path) << rep.dump() << "\n";
  std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  // Line-buffered, so a run the device or the kit ends early still leaves
  // every finished line in the log.
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  try {
    return Main(argc, argv);
  } catch (const std::exception& e) {
    std::printf("FAIL  uncaught exception: %s\n", e.what());
    std::printf("FAILED: %d failure(s) before it\n", failures);
    return 1;
  }
}
