// Provider registration: Qwen3Guard-Gen-0.6B and Qwen3Guard-Stream-0.6B as
// decision providers. Pattern from pplx-decider-gufo-extension
// src/provider.cpp at e03b0ad (MIT): the generated provider metadata, then
// the probe, the resolver and the factory.
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/qwen3_guard_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/gen/runner.hpp"
#include "src/probe.hpp"
#include "src/stream/runner.hpp"

void qwen3_guard_gen_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen3_guard::kProvider_qwen3guard_gen);
  registry.AddDecisionProvider({
      .id = "qwen3guard-gen",
      .probe = &gufo::models::qwen3_guard::ProbeGen,
      .resolve = &gufo::models::qwen3_guard::ResolveGen,
      .create = &gufo::models::qwen3_guard::gen::CreateGenRunner,
  });
}

void qwen3_guard_stream_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen3_guard::kProvider_qwen3guard_stream);
  registry.AddDecisionProvider({
      .id = "qwen3guard-stream",
      .probe = &gufo::models::qwen3_guard::ProbeStream,
      .resolve = &gufo::models::qwen3_guard::ResolveStream,
      .create = &gufo::models::qwen3_guard::stream::CreateStreamRunner,
  });
}
