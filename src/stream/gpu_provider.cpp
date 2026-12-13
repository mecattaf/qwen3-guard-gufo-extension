// P1 stub; see gpu_provider.hpp.
#include "src/stream/gpu_provider.hpp"

#include <gufo/ext/decision.hpp>

#include "src/probe.hpp"

namespace gufo::models::qwen3_guard::stream {
namespace {

backbone::BackendFactories g_factories;

std::unique_ptr<gufo::ext::DecisionRunner> Create(
    const gufo::ext::DecisionRunnerOptions&, std::string* error) {
  (void)g_factories;
  if (error != nullptr)
    *error = "qwen3guard-stream-gpu is not built yet in this revision";
  return nullptr;
}

}  // namespace

void RegisterStreamGpuProvider(gufo::ext::Registry& registry,
                               const backbone::BackendFactories& factories) {
  g_factories = factories;
  registry.AddDecisionProvider({
      .id = "qwen3guard-stream-gpu",
      .probe = &ProbeStreamGpu,
      .resolve = &ResolveStreamGpu,
      .create = &Create,
  });
}

}  // namespace gufo::models::qwen3_guard::stream
