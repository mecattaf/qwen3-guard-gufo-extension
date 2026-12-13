// The hip backend of the backbone (backbone.hpp) over the engine transferred
// from gufo's qwen3_reranker (engine.hpp). Part of gufo_qwen3_guard_hip, which
// only HIP builds have. Written and compiled; not yet run on a GPU.
//
// The engine keeps no K/V between calls (the reranker scores independent
// pairs), so a state of this backend holds token ids and every Forward runs
// its whole sequence from position 0 ("re-prefill"): KeepsKv() is false.
// PrefillLast runs many sequences in one packed forward, sharing a common
// prefix (the policy preamble), and reads the readout_ids rows on the device.
#pragma once

#include <memory>
#include <string>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard::backbone::hip {

// Loads the model onto the current HIP device. Null with *err when the files
// are unusable, the shape is not Qwen3-0.6B, or the device cannot be used.
[[nodiscard]] std::unique_ptr<Backbone> CreateHipBackbone(
    const std::string& dir, const BackboneOptions& options, std::string* err);

// Number of visible HIP devices whose architecture is gfx1151 (the one the
// kernels are compiled for); 0 when HIP reports no device or fails.
[[nodiscard]] int UsableDeviceCount();

}  // namespace gufo::models::qwen3_guard::backbone::hip
