// The sized hip backend (every shape of the size table but 0.6B, see
// src/backbone/config.hpp). Entry point of the generic-GEMM engine in this
// directory; written by package gs-hipx. This revision is the P1 stub.
#pragma once

#include <memory>
#include <string>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard::backbone::hipx {

// Loads <dir> (config.json and the weights, single file or shards) onto the
// GPU. The BackboneFactory signature, so it can be BackendFactories::hip_sized.
// Returns null with *err on failure.
[[nodiscard]] std::unique_ptr<Backbone> CreateSizedHipBackbone(
    const std::string& dir, const BackboneOptions& options, std::string* err);

}  // namespace gufo::models::qwen3_guard::backbone::hipx
