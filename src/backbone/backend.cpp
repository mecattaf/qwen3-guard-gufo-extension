// Backend selection for the backbone (backbone.hpp). The CPU backend is part
// of every build. The GPU (hip) backend lives in the gufo_qwen3_guard_hip
// target, which only HIP builds have; its factory is passed in by the
// provider (src/provider.cpp, CreateHipBackbone), so this library never links
// HIP. The NPU backend's host code is here (src/backbone/npu/npu_backbone.cpp);
// its device factory comes from the provider the same way, and is called only
// after factories.npu_devices finds an NPU. A backend that is not part of the
// build, or has no device, is reported, never replaced silently.
#include <algorithm>
#include <stdexcept>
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
                                         std::string* err,
                                         const BackendFactories& factories) {
  switch (options.backend) {
    case Backend::kCpu:
      return CreateCpuBackbone(dir, options, err);
    case Backend::kHip: {
      Config cfg;
      std::string cfg_err;
      // An unreadable config falls to the 0.6B factory, which reports it.
      if (ReadConfig(dir, &cfg, &cfg_err) && !IsQwen3_0_6B(cfg)) {
        if (factories.hip_sized != nullptr)
          return factories.hip_sized(dir, options, err);
        if (err != nullptr)
          *err = "the sized hip backend (" + SizeName(cfg) +
                 ") is not part of this build; use cpu";
        return nullptr;
      }
      if (factories.hip != nullptr)
        return factories.hip(dir, options, err);
      break;
    }
    case Backend::kNpu:
      if (factories.npu != nullptr) {
        if (factories.npu_devices != nullptr && factories.npu_devices() <= 0) {
          if (err != nullptr)
            *err =
                "no XDNA NPU found (gufo::npu::ProbeDevices: no amdxdna node "
                "under /sys/class/accel); qwen3guard-stream is served on the NPU only";
          return nullptr;
        }
        return factories.npu(dir, options, err);
      }
      break;
  }
  if (err != nullptr)
    *err = "the " + std::string(BackendName(options.backend)) +
           " backend is not part of this build; use cpu";
  return nullptr;
}

bool Backbone::PrefillLast(std::span<const std::vector<std::int32_t>> seqs,
                           int keep_last, std::size_t shared_prefix,
                           std::span<const std::int32_t> head_ids,
                           float* head_logits, float* hidden,
                           const std::function<bool()>& cancelled) {
  (void)shared_prefix;  // the prefix is recomputed per sequence here
  if (keep_last < 1)
    throw std::invalid_argument("keep_last must be at least 1");
  const std::size_t H = static_cast<std::size_t>(config().hidden);
  const std::size_t kl = static_cast<std::size_t>(keep_last);
  std::vector<float> rows(kl * H);
  std::vector<int> keep(kl);
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    const auto& s = seqs[i];
    if (s.size() < kl)
      throw std::invalid_argument("sequence " + std::to_string(i) +
                                  " is shorter than the rows to read");
    for (std::size_t j = 0; j < kl; ++j)
      keep[j] = static_cast<int>(s.size() - kl + j);
    auto state = NewState(static_cast<int>(s.size()));
    if (!Forward(*state, s, keep, rows.data(), cancelled))
      return false;
    if (hidden != nullptr)
      std::copy(rows.begin(), rows.end(),
                hidden + i * kl * H);
    if (!head_ids.empty())
      Logits(rows.data(), keep_last, head_ids,
             head_logits + i * kl * head_ids.size());
  }
  return true;
}

}  // namespace gufo::models::qwen3_guard::backbone
