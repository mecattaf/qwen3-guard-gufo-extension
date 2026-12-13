// Written for this extension; see gpu_provider.hpp. The provider surface
// follows src/stream/runner.cpp and src/gen/runner.cpp of this extension.
#include "src/stream/gpu_provider.hpp"

#include <gufo/ext/json.hpp>
#include <gufo/ext/options.hpp>
#include <stdexcept>

#include "src/options.hpp"
#include "src/probe.hpp"
#include "src/stream/model.hpp"
#include "src/stream/session.hpp"

namespace gufo::models::qwen3_guard::stream {
namespace {

backbone::BackendFactories g_factories;

class GpuStreamRunner final : public gufo::ext::DecisionRunner {
public:
  GpuStreamRunner(std::unique_ptr<StreamModel> model, const Limits& limits,
                  std::string id)
      : model_(std::move(model)), sessions_(*model_, limits),
        id_(std::move(id)) {}

  json::Value Decide(const json::Value& request) override {
    // A lost GPU stays lost for this process; the runner refuses by itself
    // (the Gen runner does the same).
    if (lost_)
      throw std::runtime_error(
          "the GPU was lost after an earlier error; restart the service");
    try {
      return sessions_.Handle(request);
    } catch (const backbone::DeviceLostError& e) {
      lost_ = true;
      throw std::runtime_error(std::string("the GPU was lost: ") + e.what() +
                               "; restart the service");
    }
  }

  [[nodiscard]] std::string ModelId() const override { return id_; }

private:
  std::unique_ptr<StreamModel> model_;
  SessionManager sessions_;
  std::string id_;
  bool lost_{false};
};

std::unique_ptr<gufo::ext::DecisionRunner> Create(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  return CreateStreamGpuRunner(options, error, g_factories);
}

}  // namespace

std::unique_ptr<gufo::ext::DecisionRunner> CreateStreamGpuRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error,
    const backbone::BackendFactories& factories) {
  auto fail = [&](const std::string& m) -> std::unique_ptr<gufo::ext::DecisionRunner> {
    if (error != nullptr)
      *error = m;
    return nullptr;
  };
  StreamModel::Options mo;
  bool given = false;
  if (!ReadBackboneOptions(options.provider_options, &mo.backbone, error,
                           &given))
    return nullptr;
  if (given && mo.backbone.backend != backbone::Backend::kHip)
    return fail(
        "qwen3guard-stream-gpu serves on the GPU (hip, gfx1151) only; " +
        std::string(kBackendOption) + " " +
        std::string(backbone::BackendName(mo.backbone.backend)) +
        " is not a serving mode of this provider");
  if (factories.hip_sized == nullptr || factories.hip_devices == nullptr ||
      factories.hip_devices() < 1)
    return fail(
        "qwen3guard-stream-gpu serves on the GPU (hip, gfx1151) only, and no "
        "usable device was found (or this build has no hip backend)");
  mo.backbone.backend = backbone::Backend::kHip;
  mo.factories = factories;
  StreamLimitOptions lo;
  lo.sessions = kGpuDefaultSessions;
  lo.user_tokens = kGpuDefaultUserTokens;
  lo.response_tokens = kGpuDefaultResponseTokens;
  if (!ReadStreamLimitOptions(options.provider_options, &lo, error))
    return nullptr;
  auto model = StreamModel::Load(options.model_root, mo, error);
  if (!model)
    return nullptr;
  const backbone::Config& cfg = model->backbone().config();
  // The probe admits 4B and 8B only; any other shape is the hip factory's to
  // refuse. The id names the size, "" (a test checkpoint) the provider.
  const std::string size = backbone::SizeName(cfg);
  const long long need =
      static_cast<long long>(lo.user_tokens) + lo.response_tokens;
  if (cfg.max_positions > 0 && need > cfg.max_positions)
    return fail("--guard-stream-user-tokens plus --guard-stream-response-tokens (" +
                std::to_string(need) + ") exceed the model's " +
                std::to_string(cfg.max_positions) + " positions");
  Limits limits;
  limits.max_sessions = lo.sessions;
  limits.max_user_tokens = lo.user_tokens;
  limits.max_response_tokens = lo.response_tokens;
  limits.ttl_seconds = lo.ttl_seconds;
  limits.kv_budget_bytes = static_cast<std::size_t>(lo.kv_mib) << 20;
  try {
    return std::make_unique<GpuStreamRunner>(std::move(model), limits,
                                             size.empty() ? std::string("qwen3guard-stream-gpu")
                                               : "qwen3guard-stream-" + size);
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

void RegisterStreamGpuProvider(gufo::ext::Registry& registry,
                               const backbone::BackendFactories& factories) {
  g_factories = factories;
  registry.AddDecisionProvider({
      .id = "qwen3guard-stream-gpu",
      .probe = &ProbeStreamGpu,
      .resolve = &ResolveStreamGpu,
      .create = &Create,
  });
}

}  // namespace gufo::models::qwen3_guard::stream
