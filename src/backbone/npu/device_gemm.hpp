// The device Gemm (gemm.hpp) and the npu backend's factory: gufo's Q8Gemm and
// BfpGemm programs on the XDNA NPU through <gufo/ext/experimental/npu.hpp>.
// Written and compiled; never run (no NPU on the build machine). Only this
// file's translation unit names gufo::npu, so the rest of the backend and
// its CPU tests build and run without it.
#pragma once

#include <memory>
#include <string>

#include "src/backbone/backbone.hpp"
#include "src/backbone/config.hpp"
#include "src/backbone/npu/gemm.hpp"

namespace gufo::models::qwen3_guard::backbone::npu {

// XDNA NPUs present (gufo::npu::ProbeDevices(): sysfs only, opens nothing).
[[nodiscard]] int UsableNpuDevices();

// A device Gemm on the process's NPU (the device test's one-layer numerics).
// Opened first, it sizes both programs' arenas for `cfg` in every format, so
// a backbone still fits beside it. Null with *err when the NPU or a program
// cannot be opened.
[[nodiscard]] std::unique_ptr<Gemm> OpenDeviceGemm(const Config& cfg, int threads,
                                                   std::string* err);

// BackboneFactory of the npu backend: opens the NPU and the programs
// options.npu_formats needs (arenas sized by plan.hpp), uploads the weights
// and returns the backbone. Null with *err when there is no NPU, a program
// is missing, an upload fails, or the process already has an npu backbone.
[[nodiscard]] std::unique_ptr<Backbone> CreateDeviceNpuBackbone(
    const std::string& dir, const BackboneOptions& options, std::string* err);

}  // namespace gufo::models::qwen3_guard::backbone::npu
