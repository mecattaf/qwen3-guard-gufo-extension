// Command-line options the guard providers declare in extension.json:
//   --guard-backend cpu|hip|npu   backbone backend (default cpu; hip and npu
//                                 are planned and fail until built)
//   --guard-threads N             CPU backend worker threads (default
//                                 min(hardware threads, 16))
#pragma once

#include <gufo/ext/options.hpp>
#include <string>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard {

inline constexpr char kBackendOption[] = "--guard-backend";
inline constexpr char kThreadsOption[] = "--guard-threads";

// Fills *out from the explicit option values. Returns false with *error for
// an unknown backend or a thread count outside 1-256.
bool ReadBackboneOptions(const gufo::ext::ParsedOptions& options,
                         backbone::BackboneOptions* out, std::string* error);

}  // namespace gufo::models::qwen3_guard
