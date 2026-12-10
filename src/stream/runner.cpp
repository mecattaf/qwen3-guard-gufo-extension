// Written for this extension; see runner.hpp.
#include "src/stream/runner.hpp"

namespace gufo::models::qwen3_guard::stream {

std::unique_ptr<gufo::ext::DecisionRunner> CreateStreamRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  (void)options;
  if (error != nullptr)
    *error =
        "Qwen3Guard-Stream: the streaming runner is not part of this release "
        "of qwen3_guard (the probe, the backbone and the head layout are; "
        "see docs/STATUS.md)";
  return nullptr;
}

}  // namespace gufo::models::qwen3_guard::stream
