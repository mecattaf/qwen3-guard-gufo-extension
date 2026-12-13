// The Stream decision runner: the session API of session.hpp over
// /v1/systemone (`gufo serve decision`) or `gufo decide`.
#pragma once

#include <gufo/ext/decision.hpp>
#include <memory>
#include <string>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard::stream {

inline constexpr char kStreamModelId[] = "qwen3guard-stream-0.6b";

// Loads the model on the backend the options select (--npu or
// --guard-backend, default npu: ReadStreamBackend; cpu only with `allow_cpu`,
// which the tests set and the provider never does) with the stream limits of
// the --guard-stream-* options. The npu backend comes from `factories` and
// is used only after factories.npu_devices finds an NPU. Returns null with
// *error on failure.
[[nodiscard]] std::unique_ptr<gufo::ext::DecisionRunner> CreateStreamRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error,
    const backbone::BackendFactories& factories = {}, bool allow_cpu = false);

}  // namespace gufo::models::qwen3_guard::stream
