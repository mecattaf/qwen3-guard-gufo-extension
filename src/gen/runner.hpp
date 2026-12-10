// The Gen decision runner: the request of request.hpp in, verdicts out.
#pragma once

#include <gufo/ext/decision.hpp>
#include <memory>
#include <string>

namespace gufo::models::qwen3_guard::gen {

inline constexpr char kGenModelId[] = "qwen3guard-gen-0.6b";

// Loads the model on the backend the options select (--guard-backend,
// default cpu). Returns null with *error on failure.
[[nodiscard]] std::unique_ptr<gufo::ext::DecisionRunner> CreateGenRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error);

}  // namespace gufo::models::qwen3_guard::gen
