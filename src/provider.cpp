// Provider registration: Qwen3Guard-Gen-0.6B and Qwen3Guard-Stream-0.6B as
// decision providers. Pattern from pplx-decider-gufo-extension
// src/provider.cpp at e03b0ad (MIT): the generated provider metadata, then
// the probe, the resolver and the factory.
//
// This file is the gufo_qwen3_guard_providers target. In a HIP build that
// target links gufo_qwen3_guard_hip and has ENGINE_ENABLE_HIP=1 (as
// pplx-decider's and lfm3's host targets do), and hands the hip backbone's
// factory to the Gen runner; the runtime library and its CPU tests never link
// HIP. It always links gufo_qwen3_guard_npu (the NPU device code, whose
// gufo::npu symbols the gufo executable exports) and hands its factory to the
// Stream runner.
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/qwen3_guard_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/backbone/npu/device_gemm.hpp"
#include "src/gen/runner.hpp"
#include "src/probe.hpp"
#include "src/stream/runner.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "src/backbone/hip/hip_backbone.hpp"
#endif

namespace {

std::unique_ptr<gufo::ext::DecisionRunner> CreateGen(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  gufo::models::qwen3_guard::backbone::BackendFactories factories;
#if defined(ENGINE_ENABLE_HIP)
  factories.hip = &gufo::models::qwen3_guard::backbone::hip::CreateHipBackbone;
  factories.hip_devices =
      &gufo::models::qwen3_guard::backbone::hip::UsableDeviceCount;
#endif
  return gufo::models::qwen3_guard::gen::CreateGenRunner(options, error,
                                                         factories);
}

// Stream: cpu, or with --npu the NPU through gufo's NPU programs. The npu
// factory runs only after gufo::npu::ProbeDevices() finds an NPU
// (BackendFactories::npu_devices; docs/extension-api.md "NPU programs").
std::unique_ptr<gufo::ext::DecisionRunner> CreateStream(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  gufo::models::qwen3_guard::backbone::BackendFactories factories;
  factories.npu =
      &gufo::models::qwen3_guard::backbone::npu::CreateDeviceNpuBackbone;
  factories.npu_devices =
      &gufo::models::qwen3_guard::backbone::npu::UsableNpuDevices;
  return gufo::models::qwen3_guard::stream::CreateStreamRunner(options, error,
                                                               factories);
}

}  // namespace

void qwen3_guard_gen_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen3_guard::kProvider_qwen3guard_gen);
  registry.AddDecisionProvider({
      .id = "qwen3guard-gen",
      .probe = &gufo::models::qwen3_guard::ProbeGen,
      .resolve = &gufo::models::qwen3_guard::ResolveGen,
      .create = &CreateGen,
  });
}

void qwen3_guard_stream_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen3_guard::kProvider_qwen3guard_stream);
  registry.AddDecisionProvider({
      .id = "qwen3guard-stream",
      .probe = &gufo::models::qwen3_guard::ProbeStream,
      .resolve = &gufo::models::qwen3_guard::ResolveStream,
      .create = &CreateStream,
  });
}
