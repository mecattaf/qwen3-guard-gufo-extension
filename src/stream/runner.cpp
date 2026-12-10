// Written for this extension; see runner.hpp. The provider surface (typed
// JSON in, typed JSON out, std::invalid_argument for a request the model
// rejects) follows pplx-decider-gufo-extension src/runner.cpp at e03b0ad
// (MIT); no code copied.
#include "src/stream/runner.hpp"

#include <gufo/ext/json.hpp>

#include "src/options.hpp"
#include "src/stream/model.hpp"
#include "src/stream/session.hpp"

namespace gufo::models::qwen3_guard::stream {
namespace {

class StreamRunner final : public gufo::ext::DecisionRunner {
public:
  StreamRunner(std::unique_ptr<StreamModel> model, const Limits& limits)
      : model_(std::move(model)), sessions_(*model_, limits) {}

  json::Value Decide(const json::Value& request) override {
    return sessions_.Handle(request);
  }

  [[nodiscard]] std::string ModelId() const override { return kStreamModelId; }

private:
  std::unique_ptr<StreamModel> model_;
  SessionManager sessions_;
};

}  // namespace

std::unique_ptr<gufo::ext::DecisionRunner> CreateStreamRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  StreamModel::Options mo;
  if (!ReadBackboneOptions(options.provider_options, &mo.backbone, error))
    return nullptr;
  if (mo.backbone.backend == backbone::Backend::kHip) {
    // The hip backend keeps no K/V between calls (it re-runs a sequence from
    // its start), which suits Gen's one-shot verdicts, not a stream that
    // grows token by token.
    if (error != nullptr)
      *error =
          "the hip backend serves qwen3guard-gen only; qwen3guard-stream runs "
          "on cpu (npu planned)";
    return nullptr;
  }
  StreamLimitOptions lo;
  if (!ReadStreamLimitOptions(options.provider_options, &lo, error))
    return nullptr;
  auto model = StreamModel::Load(options.model_root, mo, error);
  if (!model)
    return nullptr;
  // A stream holds its user turn and its reply in one sequence; the
  // --guard-stream-* limits, not gufo's context option, size it.
  const int positions = model->backbone().config().max_positions;
  const long long need = lo.user_tokens + lo.response_tokens;
  if (positions > 0 && need > positions) {
    if (error != nullptr)
      *error = "--guard-stream-user-tokens plus --guard-stream-response-tokens (" +
               std::to_string(need) + ") exceed the model's " +
               std::to_string(positions) + " positions";
    return nullptr;
  }
  Limits limits;
  limits.max_sessions = lo.sessions;
  limits.max_user_tokens = lo.user_tokens;
  limits.max_response_tokens = lo.response_tokens;
  limits.ttl_seconds = lo.ttl_seconds;
  limits.kv_budget_bytes = static_cast<std::size_t>(lo.kv_mib) << 20;
  try {
    return std::make_unique<StreamRunner>(std::move(model), limits);
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::qwen3_guard::stream
