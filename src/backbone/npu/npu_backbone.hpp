// The npu backend of the backbone (backbone.hpp): Qwen3Guard-Stream on the
// XDNA NPU beside Flash-Next on the GPU.
//
// Transferred from lfm3-gufo-extension npu/ at cd7b8514 (v0.7.0, MIT,
// Copyright (c) 2026 gufo contributors; README.md, backbone.cpp, dense.cpp,
// engine.cpp): every matrix product runs on gufo's NPU programs through a
// Gemm (gemm.hpp), four per layer (q/k/v stacked, o, gate/up stacked, down);
// norms, q/k norm, RoPE, attention and the residual stream run on the host
// in FP32; a forward of at most 16 rows takes the few-row format (Q8Gemm),
// a longer one the many-row format. Changed from lfm3: the Qwen3 dense layer
// (q/k RMSNorm, no attention gate, no convolutions), BF16 safetensors instead
// of a GGUF (weights quantized at load: q8_quant.hpp, BfpGemm's own bf16
// upload), no output head (Stream's heads run on the host), and the state:
// lfm3's runtime holds one sequence and engine.cpp replays a session's
// history when another used the runtime since; here the K/V live in each
// SequenceState in host memory (attention runs on the host, the NPU holds
// only weights), so sessions never evict each other and need no replay to
// stay resident. The Stream session API's `replay` op (rebuild after
// stream_expired) is lfm3's replay at the API level.
//
// Host arithmetic: the CPU backend's (cpu_ops.hpp: fixed-order dot, RMSNorm,
// rotate-half RoPE from transformers' float32 angle table, softmax
// attention), not gufo::npu::host's: with an exact FP32 Gemm the backend gives
// the CPU backend's bits (tests/npu_backbone_test.cpp), and a row's result
// depends only on its tokens and its forward's format, never on how many rows
// share a forward or the thread count. gufo::npu::host::RopeNeox has the same
// pairing but computes its angles in double (npu_backbone_test measures the
// difference).
#pragma once

#include <memory>
#include <string>

#include "src/backbone/backbone.hpp"
#include "src/backbone/npu/gemm.hpp"

namespace gufo::models::qwen3_guard::backbone::npu {

// Loads <dir>/config.json and <dir>/model.safetensors and uploads the
// products through `gemm` in the formats options.npu_formats uses. Returns
// null with *err when the files are unusable, the model asks for an output
// head (the npu backend has none) or an upload fails.
[[nodiscard]] std::unique_ptr<Backbone> CreateNpuBackbone(
    const std::string& dir, const BackboneOptions& options,
    std::unique_ptr<Gemm> gemm, std::string* err);

// Forwards run per format (instrumentation for tests): see NpuCounters.
struct NpuCounters {
  long long forwards[3]{0, 0, 0};  // indexed by NpuFormat
  long long rows[3]{0, 0, 0};
};
// The counters of an npu backbone; null for another backend.
[[nodiscard]] const NpuCounters* CountersOf(const Backbone& b);

}  // namespace gufo::models::qwen3_guard::backbone::npu
