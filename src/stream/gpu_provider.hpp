// Provider qwen3guard-stream-gpu: Qwen3Guard-Stream-4B and -8B on the GPU.
// Owner: gs-stream (P5). This revision is the P1 stub: it registers the
// provider (probe, resolve) with a runner that refuses.
#pragma once

#include <gufo/ext/registry.hpp>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard::stream {

// Adds the decision provider to `registry`. `factories` (the sized hip
// factory in a HIP build) is kept for the runner the provider creates.
void RegisterStreamGpuProvider(gufo::ext::Registry& registry,
                               const backbone::BackendFactories& factories);

}  // namespace gufo::models::qwen3_guard::stream
