// Provider qwen3guard-stream-gpu: Qwen3Guard-Stream-4B and -8B on the GPU.
//
// The backbone runs on Backend::kHip (the sized hip engine, no output head),
// whose states keep token ids and no K/V (KeepsKv() false); the two head
// stacks run on the host in FP32 on the final-norm hidden rows
// (src/stream/heads.cpp). The provider never serves from the CPU: it needs a
// gfx1151 GPU and refuses otherwise. The session API is src/stream/session.hpp
// (the same JSON as the 0.6B provider). Because every push re-runs the whole
// sequence on such a backend, the defaults are small: 4 sessions, 1024 user
// tokens, 1024 reply tokens.
#pragma once

#include <gufo/ext/decision.hpp>
#include <gufo/ext/registry.hpp>
#include <memory>
#include <string>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard::stream {

inline constexpr int kGpuDefaultSessions = 4;
inline constexpr int kGpuDefaultUserTokens = 1024;
inline constexpr int kGpuDefaultResponseTokens = 1024;

// Adds the decision provider to `registry`. `factories` (the sized hip
// factory in a HIP build) is kept for the runner the provider creates.
void RegisterStreamGpuProvider(gufo::ext::Registry& registry,
                               const backbone::BackendFactories& factories);

// The runner behind the provider. Fails with *error when `factories` has no
// sized hip factory or no usable GPU (hip_devices() < 1), when the options
// name another backend than hip, or when the model does not load. The backend
// is Backend::kHip; there is no CPU fallback.
[[nodiscard]] std::unique_ptr<gufo::ext::DecisionRunner> CreateStreamGpuRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error,
    const backbone::BackendFactories& factories);

}  // namespace gufo::models::qwen3_guard::stream
