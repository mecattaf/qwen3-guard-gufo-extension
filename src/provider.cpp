// Provider registration, all decision providers:
//   qwen3guard-gen         Qwen3Guard-Gen 0.6B, 4B, 8B on the GPU
//   qwen3guard-stream      Qwen3Guard-Stream-0.6B on the XDNA NPU
//   qwen3guard-stream-gpu  Qwen3Guard-Stream 4B and 8B on the GPU
//   qwen3-saferl           Qwen3-4B-SafeRL, bounded greedy completion, GPU
// Release 0.1.0 registered Gen-0.6B only; Stream-0.6B joined in 0.2.0; the
// sized models and their providers join in the release after it.
// Pattern from pplx-decider-gufo-extension src/provider.cpp at e03b0ad (MIT): the generated provider metadata, then
// the probe, the resolver and the factory.
//
// This file is the gufo_qwen3_guard_providers target. In a HIP build that
// target links gufo_qwen3_guard_hip and has ENGINE_ENABLE_HIP=1 (as
// pplx-decider's and lfm3's host targets do), and hands the hip backbone
// factories to the GPU runners: `hip` (the fused 0.6B engine) and
// `hip_sized` (the generic-GEMM engine for every other shape); the runtime
// library and its CPU tests never link HIP. Gen serves on the GPU only: with
// no usable gfx1151 device and no explicit --guard-backend it fails instead of
// falling back to the CPU. Stream-GPU and SafeRL refuse anything but hip. The
// target always links gufo_qwen3_guard_npu (the NPU device code, whose
// gufo::npu symbols the gufo executable exports) and hands its factory to the
// 0.6B Stream runner, which serves on the NPU only.
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/qwen3_guard_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/backbone/npu/device_gemm.hpp"
#include "src/chat/provider.hpp"
#include "src/gen/runner.hpp"
#include "src/probe.hpp"
#include "src/options.hpp"
#include "src/stream/gpu_provider.hpp"
#include "src/stream/runner.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "src/backbone/hip/hip_backbone.hpp"
#include "src/backbone/hipx/hipx_backbone.hpp"
#endif

namespace {

// The GPU factories of this build: none without HIP, so every GPU provider
// then refuses to serve.
gufo::models::qwen3_guard::backbone::BackendFactories GpuFactories() {
  gufo::models::qwen3_guard::backbone::BackendFactories factories;
#if defined(ENGINE_ENABLE_HIP)
  factories.hip = &gufo::models::qwen3_guard::backbone::hip::CreateHipBackbone;
  factories.hip_sized =
      &gufo::models::qwen3_guard::backbone::hipx::CreateSizedHipBackbone;
  factories.hip_devices =
      &gufo::models::qwen3_guard::backbone::hip::UsableDeviceCount;
#endif
  return factories;
}

std::unique_ptr<gufo::ext::DecisionRunner> CreateGen(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  const auto factories = GpuFactories();
  const bool given = gufo::ext::FindOption<std::string>(
                         options.provider_options,
                         gufo::models::qwen3_guard::kBackendOption) != nullptr;
  if (!given && (factories.hip == nullptr || factories.hip_devices == nullptr ||
                 factories.hip_devices() < 1)) {
    if (error != nullptr)
      *error =
          "qwen3guard-gen serves on the GPU (hip, gfx1151) only, and no usable "
          "device was found; --guard-backend cpu is a test and reference path";
    return nullptr;
  }
  return gufo::models::qwen3_guard::gen::CreateGenRunner(options, error,
                                                         factories);
}

// Stream: the NPU through gufo's NPU programs, and nothing else (the cpu
// backend is a test reference; the runner refuses it). The npu factory runs
// only after gufo::npu::ProbeDevices() finds an NPU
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

void qwen3_guard_stream_gpu_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_qwen3_guard::
                           kProvider_qwen3guard_stream_gpu);
  gufo::models::qwen3_guard::stream::RegisterStreamGpuProvider(registry,
                                                               GpuFactories());
}

void qwen3_guard_saferl_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen3_guard::kProvider_qwen3_saferl);
  gufo::models::qwen3_guard::chat::RegisterSafeRlProvider(registry,
                                                          GpuFactories());
}
