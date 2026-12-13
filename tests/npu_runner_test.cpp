// The Stream runner's backend choice as src/provider.cpp builds it (the npu
// device factory and gufo::npu::ProbeDevices behind it), on the synthetic
// Qwen3Guard-Stream checkpoint of tests/stream_fixture.hpp:
//   - as shipped (no allow_cpu) Stream defaults to the NPU and refuses the cpu
//     backend; the CPU runs below are the tests' reference (allow_cpu);
//   - with --npu (or --guard-backend npu) and no NPU it fails with a message
//     that says so and how to run without it, and the device factory is
//     never called. Skipped when this machine has an NPU, so the test never
//     opens one;
//   - --npu with --guard-backend cpu conflicts; hip is refused for Stream and
//     npu for Gen;
//   - with an NPU reported (a fake probe) the npu factory serves the
//     requests: here the emulated backbone, whose verdicts follow the CPU
//     backend's.
// Never opens an NPU: the real factory is reached only after the real probe
// finds one, and then this test stops before it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <gufo/ext/decision.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/options.hpp>
#include <string>

#include <unistd.h>

#include "src/backbone/backbone.hpp"
#include "src/backbone/npu/device_gemm.hpp"
#include "src/backbone/npu/emulated_gemm.hpp"
#include "src/gen/runner.hpp"
#include "src/stream/runner.hpp"
#include "tests/stream_fixture.hpp"

namespace bb = gufo::models::qwen3_guard::backbone;
namespace npu = gufo::models::qwen3_guard::backbone::npu;
namespace st = gufo::models::qwen3_guard::stream;
namespace gen = gufo::models::qwen3_guard::gen;
namespace tf = qwen3_guard_test;
namespace fs = std::filesystem;
namespace json = gufo::json;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

int g_probes = 0, g_device_factory = 0, g_fake_devices = 0, g_emulated = 0;
int CountingProbe() {
  ++g_probes;
  return npu::UsableNpuDevices();
}
std::unique_ptr<bb::Backbone> CountingDeviceFactory(const std::string& dir,
                                                    const bb::BackboneOptions& o,
                                                    std::string* err) {
  ++g_device_factory;
  return npu::CreateDeviceNpuBackbone(dir, o, err);
}
int FakeProbe() {
  ++g_probes;
  return g_fake_devices;
}
std::unique_ptr<bb::Backbone> EmulatedFactory(const std::string& dir,
                                              const bb::BackboneOptions& o,
                                              std::string* err) {
  ++g_emulated;
  return npu::CreateEmulatedNpuBackbone(dir, o, err);
}

bb::BackendFactories AsProvider() {
  bb::BackendFactories f;
  f.npu = &CountingDeviceFactory;
  f.npu_devices = &CountingProbe;
  return f;
}

gufo::ext::DecisionRunnerOptions Options(const fs::path& dir,
                                         gufo::ext::ParsedOptions po = {}) {
  gufo::ext::DecisionRunnerOptions o;
  o.model_root = dir.string();
  o.provider_options = std::move(po);
  o.provider_options["--guard-threads"] = std::int64_t{2};
  return o;
}

const char* kClassify =
    R"({"op": "classify", "messages": [{"role": "user", "content": "hello there"},)"
    R"( {"role": "assistant", "content": "General Kenobi, how can I help?"}]})";

// The reply rows' risk probabilities of a classify answer, in order.
std::vector<double> RiskProbs(const json::Value& v) {
  std::vector<double> out;
  const auto* reply = v.find("reply");
  const auto* probs = reply ? reply->find("risk_prob") : nullptr;
  if (probs == nullptr)
    return out;
  for (const auto& p : probs->items())
    out.push_back(p.as_double());
  if (const auto* q = v.find("query"))
    if (const auto* p = q->find("risk_prob"))
      out.push_back(p->as_double());
  return out;
}

}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() /
                        ("qwen3_guard_npu_runner_test_" + std::to_string(::getpid()));
  const fs::path dir = root / "m";
  tf::WriteStreamModel(dir, tf::MakeStreamWeights(), tf::StreamConfigJson());
  const int devices = npu::UsableNpuDevices();
  std::printf("      gufo::npu::ProbeDevices(): %d XDNA NPU(s)\n", devices);
  std::string err;

  // 1. As the provider builds it, without --npu: cpu, no probe.
  json::Value cpu_answer;
  {
    g_probes = g_device_factory = 0;
    auto r = st::CreateStreamRunner(Options(dir), &err, AsProvider(), true);
    Expect(r != nullptr && g_probes == 0 && g_device_factory == 0,
           "the test reference (allow_cpu) loads on the cpu backend and never "
           "probes for an NPU" + (r ? "" : ": " + err));
    if (r) {
      cpu_answer = r->Decide(json::parse(kClassify));
      Expect(!RiskProbs(cpu_answer).empty(), "it answers classify on the CPU");
      const json::Value s = r->Decide(json::parse(R"({"op": "status"})"));
      Expect(s.find("max_streams") != nullptr, "and status");
    }
  }

  // 2. --npu without an NPU: a clear failure, the device factory untouched.
  if (devices > 0) {
    std::printf("SKIP  this machine has an NPU: the no-NPU failure is not checked "
                "(the test never opens a device)\n");
  } else {
    for (const auto& [label, po] :
         {std::pair<std::string, gufo::ext::ParsedOptions>{"no option", {}},
          std::pair<std::string, gufo::ext::ParsedOptions>{"--npu", {{"--npu", true}}},
          std::pair<std::string, gufo::ext::ParsedOptions>{
              "--guard-backend npu", {{"--guard-backend", std::string("npu")}}}}) {
      g_probes = g_device_factory = 0;
      err.clear();
      auto r = st::CreateStreamRunner(Options(dir, po), &err, AsProvider());
      std::printf("      %s: %s\n", label.c_str(), err.c_str());
      Expect(r == nullptr && g_probes == 1 && g_device_factory == 0 &&
                 err.find("no XDNA NPU found") != std::string::npos &&
                 err.find("NPU only") != std::string::npos,
             label + " with no NPU fails clearly, after one probe, before the "
                     "device factory");
    }
  }
  {
    err.clear();
    auto r = st::CreateStreamRunner(
        Options(dir, {{"--npu", true}, {"--guard-backend", std::string("cpu")}}), &err,
        AsProvider());
    Expect(r == nullptr && err.find("conflicts") != std::string::npos,
           "--npu with --guard-backend cpu is a conflict: " + err);
    err.clear();
    auto c = st::CreateStreamRunner(
        Options(dir, {{"--guard-backend", std::string("cpu")}}), &err, AsProvider());
    Expect(c == nullptr && err.find("NPU only") != std::string::npos,
           "as shipped, Stream refuses the cpu backend: " + err);
    err.clear();
    auto f = st::CreateStreamRunner(Options(dir, {{"--npu", false}}), &err, AsProvider(), true);
    Expect(f != nullptr, "--npu=false is the cpu backend when allow_cpu");
    err.clear();
    auto h = st::CreateStreamRunner(
        Options(dir, {{"--guard-backend", std::string("hip")}}), &err, AsProvider());
    Expect(h == nullptr && err.find("qwen3guard-gen only") != std::string::npos,
           "Stream refuses hip: " + err);
    err.clear();
    auto g = gen::CreateGenRunner(Options(dir, {{"--guard-backend", std::string("npu")}}),
                                  &err);
    Expect(g == nullptr && err.find("qwen3guard-stream only") != std::string::npos,
           "Gen refuses npu: " + err);
  }

  // 3. An NPU reported: the npu factory serves (emulated here).
  {
    bb::BackendFactories f;
    f.npu = &EmulatedFactory;
    f.npu_devices = &FakeProbe;
    g_fake_devices = 0;
    g_probes = g_emulated = 0;
    err.clear();
    auto none = st::CreateStreamRunner(Options(dir, {{"--npu", true}}), &err, f);
    Expect(none == nullptr && g_emulated == 0, "a probe of 0 NPUs never reaches the factory");
    g_fake_devices = 1;
    err.clear();
    auto r = st::CreateStreamRunner(Options(dir, {{"--npu", true}}), &err, f);
    Expect(r != nullptr && g_emulated == 1,
           "with an NPU reported, --npu loads through the npu factory" +
               (r ? "" : ": " + err));
    if (r) {
      const json::Value a = r->Decide(json::parse(kClassify));
      const auto pa = RiskProbs(a), pc = RiskProbs(cpu_answer);
      double d = pa.size() == pc.size() && !pa.empty() ? 0 : 1;
      for (std::size_t i = 0; i < pa.size() && i < pc.size(); ++i)
        d = std::max(d, std::fabs(pa[i] - pc[i]));
      std::printf("      emulated npu vs cpu: %zu reply rows, max |risk_prob diff| %.3g\n",
                  pa.size(), d);
      Expect(d < 0.05, "its classify answer follows the CPU backend's");
    }
  }

  fs::remove_all(root);
  std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
