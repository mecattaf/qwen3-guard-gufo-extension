// Host-only (no accelerator) probing of a model directory.
//
// Pattern from gufo src/models/qwen3_reranker/probe.{hpp,cpp} at 06aea4c2
// (MIT, gufo contributors): the probe claims a directory by the model's own
// files, cheaply and without a device; Resolve explains what is missing or
// unsupported. Changed: the markers below.
//   Gen     config.json names Qwen3ForCausalLM and tokenizer_config.json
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
[[nodiscard]] bool ProbeStream(std::string_view model_root);
[[nodiscard]] bool ResolveStream(std::string_view model_root,
                                 std::string* error);

}  // namespace gufo::models::qwen3_guard
