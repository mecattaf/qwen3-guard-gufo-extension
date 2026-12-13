// Host-only (no accelerator) probing of a model directory.
//
// Pattern from gufo src/models/qwen3_reranker/probe.{hpp,cpp} at 06aea4c2
// (MIT, gufo contributors): the probe claims a directory by the model's own
// files, cheaply and without a device; Resolve explains what is missing or
// unsupported. Changed: the markers below.
//   Gen     config.json names Qwen3ForCausalLM, the shape is one of the size
//           table's (0.6B, 4B, 8B; backbone/config.hpp), the weights are
//           model.safetensors or its shards, and tokenizer_config.json
//           holds the Qwen3Guard-Gen chat template (its "<BEGIN SAFETY
//           POLICY>" and "'Safety: Controversial'" text). A plain Qwen3
//           model, the reranker and the embedding model are not claimed.
//   Stream  config.json names Qwen3ForGuardModel and declares the guard
//           heads (guard_inner_size, num_risk_level, num_category,
//           num_query_risk_level, num_query_category).
#pragma once

#include <string>
#include <string_view>

namespace gufo::models::qwen3_guard {

[[nodiscard]] bool ProbeGen(std::string_view model_root);
[[nodiscard]] bool ResolveGen(std::string_view model_root, std::string* error);
// The 0.6B Stream checkpoint only (the NPU provider's claim); 4B and 8B are
// ProbeStreamGpu's.
[[nodiscard]] bool ProbeStream(std::string_view model_root);
[[nodiscard]] bool ResolveStream(std::string_view model_root,
                                 std::string* error);
//   Stream (GPU)  Qwen3ForGuardModel with the guard heads and hidden 2560 or
//                 4096 (the 4B and 8B shapes), single file or shards.
[[nodiscard]] bool ProbeStreamGpu(std::string_view model_root);
[[nodiscard]] bool ResolveStreamGpu(std::string_view model_root,
                                    std::string* error);
//   SafeRL        Qwen3ForCausalLM of the 4B shape without the Gen template,
//                 whose README.md names Qwen3-4B-SafeRL. A plain Qwen3-4B
//                 (no such README) and the reranker are not claimed.
[[nodiscard]] bool ProbeSaferl(std::string_view model_root);
[[nodiscard]] bool ResolveSaferl(std::string_view model_root,
                                 std::string* error);

}  // namespace gufo::models::qwen3_guard
