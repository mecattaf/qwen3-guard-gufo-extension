// The CPU backend of the backbone (backbone.hpp).
#pragma once

#include <memory>
#include <string>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard::backbone {

[[nodiscard]] std::unique_ptr<Backbone> CreateCpuBackbone(
    const std::string& dir, const BackboneOptions& options, std::string* err);

}  // namespace gufo::models::qwen3_guard::backbone
