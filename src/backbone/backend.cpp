// Backend selection for the backbone (backbone.hpp). The CPU backend is part
// of every build; the GPU (hip) and NPU backends are planned and report that
// they are not built yet instead of falling back silently.
#include <string>

#include "src/backbone/backbone.hpp"
#include "src/backbone/cpu_backbone.hpp"

namespace gufo::models::qwen3_guard::backbone {

std::string_view BackendName(Backend b) {
  switch (b) {
    case Backend::kCpu:
      return "cpu";
    case Backend::kHip:
      return "hip";
    case Backend::kNpu:
      return "npu";
  }
  return "unknown";
}

bool ParseBackend(std::string_view name, Backend* out) {
  if (name == "cpu")
    *out = Backend::kCpu;
  else if (name == "hip")
    *out = Backend::kHip;
  else if (name == "npu")
    *out = Backend::kNpu;
  else
    return false;
  return true;
}

std::unique_ptr<Backbone> CreateBackbone(const std::string& dir,
                                         const BackboneOptions& options,
                                         std::string* err) {
  switch (options.backend) {
    case Backend::kCpu:
      return CreateCpuBackbone(dir, options, err);
    case Backend::kHip:
    case Backend::kNpu:
      break;
  }
  if (err != nullptr)
    *err = "the " + std::string(BackendName(options.backend)) +
           " backend is not part of this build; use cpu";
  return nullptr;
}

}  // namespace gufo::models::qwen3_guard::backbone
