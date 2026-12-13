// Written for this extension; see options.hpp.
#include "src/options.hpp"

#include <cstdint>

namespace gufo::models::qwen3_guard {

bool ReadBackboneOptions(const gufo::ext::ParsedOptions& options,
                         backbone::BackboneOptions* out, std::string* error,
                         bool* backend_given) {
  if (backend_given != nullptr)
    *backend_given = false;
  if (const auto* b =
          gufo::ext::FindOption<std::string>(options, kBackendOption)) {
    if (backend_given != nullptr)
      *backend_given = true;
    if (!backbone::ParseBackend(*b, &out->backend)) {
      if (error != nullptr)
        *error = std::string(kBackendOption) + ": unknown backend \"" + *b +
                 "\" (cpu, hip or npu)";
      return false;
    }
  }
  if (const auto* t =
          gufo::ext::FindOption<std::int64_t>(options, kThreadsOption)) {
    if (*t < 1 || *t > 256) {
      if (error != nullptr)
        *error = std::string(kThreadsOption) + " must be from 1 to 256";
      return false;
    }
    out->threads = static_cast<int>(*t);
  }
  return true;
}

bool ReadStreamBackend(const gufo::ext::ParsedOptions& options,
                       backbone::BackboneOptions* out, std::string* error,
                       bool allow_cpu) {
  bool given = false;
  if (!ReadBackboneOptions(options, out, error, &given))
    return false;
  if (!allow_cpu && !given)
    out->backend = backbone::Backend::kNpu;  // the shipped default
  const auto* npu = gufo::ext::FindOption<bool>(options, kNpuOption);
  if (npu != nullptr && *npu) {
    if (given && out->backend != backbone::Backend::kNpu) {
      if (error != nullptr)
        *error = std::string(kNpuOption) + " conflicts with " + kBackendOption +
                 " " + std::string(backbone::BackendName(out->backend));
      return false;
    }
    out->backend = backbone::Backend::kNpu;
  }
  if (out->backend == backbone::Backend::kHip) {
    // The hip backend keeps no K/V between calls (it re-runs a sequence from
    // its start), which suits Gen's one-shot verdicts, not a stream that
    // grows token by token.
    if (error != nullptr)
      *error =
          "the hip backend serves qwen3guard-gen only; qwen3guard-stream runs "
          "on the NPU";
    return false;
  }
  if (!allow_cpu && out->backend == backbone::Backend::kCpu) {
    // The CPU backend is the tests' reference, not a served backend.
    if (error != nullptr)
      *error =
          "qwen3guard-stream is served on the XDNA NPU only; the cpu backend "
          "is a test reference";
    return false;
  }
  return true;
}

backbone::Backend ChooseGenBackend(bool given, backbone::Backend named,
                                   const backbone::BackendFactories& factories) {
  if (given)
    return named;
  if (factories.hip != nullptr && factories.hip_devices != nullptr &&
      factories.hip_devices() > 0)
    return backbone::Backend::kHip;
  return backbone::Backend::kCpu;
}

bool ReadStreamLimitOptions(const gufo::ext::ParsedOptions& options,
                            StreamLimitOptions* out, std::string* error) {
  auto read = [&](const char* name, long long lo, long long hi,
                  long long* value) {
    if (const auto* v = gufo::ext::FindOption<std::int64_t>(options, name)) {
      if (*v < lo || *v > hi) {
        if (error != nullptr)
          *error = std::string(name) + " must be from " + std::to_string(lo) +
                   " to " + std::to_string(hi);
        return false;
      }
      *value = *v;
    }
    return true;
  };
  long long sessions = out->sessions, user = out->user_tokens,
            reply = out->response_tokens, ttl = out->ttl_seconds,
            kv = out->kv_mib;
  if (!read(kStreamSessionsOption, 1, 64, &sessions) ||
      !read(kStreamUserTokensOption, 16, 8192, &user) ||
      !read(kStreamResponseTokensOption, 16, 8192, &reply) ||
      !read(kStreamTtlOption, 1, 86400, &ttl) ||
      !read(kStreamKvMibOption, 1, 1048576, &kv))
    return false;
  out->sessions = static_cast<int>(sessions);
  out->user_tokens = static_cast<int>(user);
  out->response_tokens = static_cast<int>(reply);
  out->ttl_seconds = static_cast<int>(ttl);
  out->kv_mib = kv;
  return true;
}

}  // namespace gufo::models::qwen3_guard
