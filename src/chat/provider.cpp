// P1 stub; see provider.hpp.
#include "src/chat/provider.hpp"

#include <gufo/ext/decision.hpp>

#include "src/probe.hpp"

namespace gufo::models::qwen3_guard::chat {
namespace {

backbone::BackendFactories g_factories;

std::unique_ptr<gufo::ext::DecisionRunner> Create(
    const gufo::ext::DecisionRunnerOptions&, std::string* error) {
  (void)g_factories;
  if (error != nullptr)
    *error = "qwen3-saferl is not built yet in this revision";
  return nullptr;
}

}  // namespace

void RegisterSafeRlProvider(gufo::ext::Registry& registry,
                            const backbone::BackendFactories& factories) {
  g_factories = factories;
  registry.AddDecisionProvider({
      .id = "qwen3-saferl",
      .probe = &ProbeSaferl,
      .resolve = &ResolveSaferl,
      .create = &Create,
  });
}

}  // namespace gufo::models::qwen3_guard::chat
