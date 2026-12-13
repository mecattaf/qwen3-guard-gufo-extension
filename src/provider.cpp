// Provider registration: Qwen3Guard-Gen (0.6B, 4B, 8B), Qwen3Guard-Stream
// 4B and 8B on the GPU (qwen3guard-stream-gpu) and Qwen3-4B-SafeRL
// (qwen3-saferl) as decision providers. The 0.6B Stream provider and its NPU
// backend stay in the tree as test targets; nothing here registers them.
// Pattern from pplx-decider-gufo-extension src/provider.cpp at e03b0ad (MIT): the generated provider metadata, then
// the probe, the resolver and the factory.
//
// This file is the gufo_qwen3_guard_providers target. In a HIP build that
// target links gufo_qwen3_guard_hip and has ENGINE_ENABLE_HIP=1 (as
// pplx-decider's and lfm3's host targets do), and hands the hip backbone's
// factory to the Gen runner; the runtime library and its CPU tests never link
// HIP. Gen serves on the GPU only: with no usable gfx1151 device and no
// explicit --guard-backend it fails instead of falling back to the CPU.
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/qwen3_guard_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/chat/provider.hpp"
#include "src/gen/runner.hpp"
#include "src/probe.hpp"
#include "src/options.hpp"
#include "src/stream/gpu_provider.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "src/backbone/hip/hip_backbone.hpp"
#include "src/backbone/hipx/hipx_backbone.hpp"
#endif

namespace {

gufo::models::qwen3_guard::backbone::BackendFactories Factories() {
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
  const auto factories = Factories();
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

void qwen3_guard_stream_gpu_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_qwen3_guard::
                           kProvider_qwen3guard_stream_gpu);
  gufo::models::qwen3_guard::stream::RegisterStreamGpuProvider(registry,
                                                               Factories());
}

void qwen3_guard_saferl_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen3_guard::kProvider_qwen3_saferl);
  gufo::models::qwen3_guard::chat::RegisterSafeRlProvider(registry,
                                                          Factories());
}
