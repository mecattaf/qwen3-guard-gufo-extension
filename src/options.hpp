// Command-line options the guard providers declare in extension.json:
//   --guard-backend cpu|hip|npu   backbone backend (default cpu; hip and npu
//                                 are planned and fail until built)
//   --guard-threads N             CPU backend worker threads (default
//                                 min(hardware threads, 16))
// and for qwen3guard-stream (src/stream/session.hpp "Limits"):
//   --guard-stream-sessions N        open streams (default 4)
//   --guard-stream-user-tokens N     user-turn tokens (default 1024)
//   --guard-stream-response-tokens N reply tokens per stream (default 2048)
//   --guard-stream-ttl S             idle seconds before a stream is dropped
//                                    (default 600)
//   --guard-stream-kv-mib N          K/V budget in MiB (default: one stream
//                                    more than --guard-stream-sessions)
#pragma once

#include <gufo/ext/options.hpp>
#include <string>

#include "src/backbone/backbone.hpp"

namespace gufo::models::qwen3_guard {

inline constexpr char kBackendOption[] = "--guard-backend";
inline constexpr char kThreadsOption[] = "--guard-threads";
inline constexpr char kStreamSessionsOption[] = "--guard-stream-sessions";
inline constexpr char kStreamUserTokensOption[] = "--guard-stream-user-tokens";
inline constexpr char kStreamResponseTokensOption[] =
    "--guard-stream-response-tokens";
inline constexpr char kStreamTtlOption[] = "--guard-stream-ttl";
inline constexpr char kStreamKvMibOption[] = "--guard-stream-kv-mib";

// Fills *out from the explicit option values. Returns false with *error for
// an unknown backend or a thread count outside 1-256.
bool ReadBackboneOptions(const gufo::ext::ParsedOptions& options,
                         backbone::BackboneOptions* out, std::string* error);

// The stream limits from the explicit option values; each must be within
// its range (sessions 1-64, user tokens 16-8192, reply tokens 16-8192, TTL
// 1-86400 s, K/V budget 1-1048576 MiB).
struct StreamLimitOptions {
  int sessions{4};
  int user_tokens{1024};
  int response_tokens{2048};
  int ttl_seconds{600};
  long long kv_mib{0};  // 0: the default budget
};
bool ReadStreamLimitOptions(const gufo::ext::ParsedOptions& options,
                            StreamLimitOptions* out, std::string* error);

}  // namespace gufo::models::qwen3_guard
