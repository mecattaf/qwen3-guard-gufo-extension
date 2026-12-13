// The sized hip backend: the Backbone (backbone.hpp) of the generic-GEMM
// engine in this directory (engine.hpp), for every shape of the size table
// (src/backbone/config.hpp) other than 0.6B, which stays on src/backbone/hip.
// It behaves as the 0.6B hip backend does (src/backbone/hip/hip_backbone.cpp):
// states keep token ids, not K/V (KeepsKv() false), so every Forward runs the
// sequence again from position 0; cancellation between layers; a lost device
// throws DeviceLostError. Unlike it, any head ids are read on the device in
// the same pass, and a shared prefix is recomputed per sequence (the same
// result: rows depend only on their own sequence).
//
// Written for this extension; compiled for gfx1151.
#pragma once

#include <memory>
#include <string>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard::backbone::hipx {

// Loads <dir> (config.json and the weights, single file or shards) onto the
// GPU. The BackboneFactory signature, so it is BackendFactories::hip_sized.
// It also accepts the 0.6B shape when called directly (the device test
// compares it with the 0.6B backend). Returns null with *err on failure.
[[nodiscard]] std::unique_ptr<Backbone> CreateSizedHipBackbone(
    const std::string& dir, const BackboneOptions& options, std::string* err);

}  // namespace gufo::models::qwen3_guard::backbone::hipx
