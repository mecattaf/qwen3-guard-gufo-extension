// The Stream decision runner. Not in this release: the factory reports that
// instead of serving a partial model (docs/STATUS.md). The planned session
// API (open/user/push/close/classify/replay) is in docs/DESIGN.md "Stream".
#pragma once

#include <gufo/ext/decision.hpp>
#include <memory>
#include <string>

namespace gufo::models::qwen3_guard::stream {

inline constexpr char kStreamModelId[] = "qwen3guard-stream-0.6b";

[[nodiscard]] std::unique_ptr<gufo::ext::DecisionRunner> CreateStreamRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error);

}  // namespace gufo::models::qwen3_guard::stream
