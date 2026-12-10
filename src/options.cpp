// Written for this extension; see options.hpp.
#include "src/options.hpp"

#include <cstdint>

namespace gufo::models::qwen3_guard {

bool ReadBackboneOptions(const gufo::ext::ParsedOptions& options,
                         backbone::BackboneOptions* out, std::string* error) {
  if (const auto* b =
          gufo::ext::FindOption<std::string>(options, kBackendOption)) {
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

}  // namespace gufo::models::qwen3_guard
