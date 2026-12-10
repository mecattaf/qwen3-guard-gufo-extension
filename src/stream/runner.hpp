// The Stream decision runner: the session API of session.hpp over
// /v1/systemone (`gufo serve decision`) or `gufo decide`.
#pragma once

#include <gufo/ext/decision.hpp>
#include <memory>
#include <string>

namespace gufo::models::qwen3_guard::stream {

inline constexpr char kStreamModelId[] = "qwen3guard-stream-0.6b";

// Loads the model on the backend the options select (--guard-backend,
// default cpu) with the stream limits of the --guard-stream-* options.
// Returns null with *error on failure.
[[nodiscard]] std::unique_ptr<gufo::ext::DecisionRunner> CreateStreamRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error);

}  // namespace gufo::models::qwen3_guard::stream
