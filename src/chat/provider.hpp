// Provider qwen3-saferl: Qwen3-4B-SafeRL as a bounded greedy completion on
// the decision endpoint. Owner: gs-saferl (P6). This revision is the P1 stub:
// it registers the provider (probe, resolve) with a runner that refuses.
#pragma once

#include <gufo/ext/registry.hpp>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard::chat {

inline constexpr char kSafeRlModelId[] = "qwen3-4b-saferl";

// Adds the decision provider to `registry`. `factories` (the sized hip
// factory in a HIP build) is kept for the runner the provider creates.
void RegisterSafeRlProvider(gufo::ext::Registry& registry,
                            const backbone::BackendFactories& factories);

}  // namespace gufo::models::qwen3_guard::chat
