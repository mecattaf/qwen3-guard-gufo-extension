// The Gen decision runner. The provider surface (a typed JSON request in, a
// typed JSON result out, std::invalid_argument for a request the model
// rejects) follows pplx-decider-gufo-extension src/runner.cpp at e03b0ad
// (MIT); no code copied.
#include "src/gen/runner.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>
#include <gufo/ext/json.hpp>
#include <gufo/ext/options.hpp>
#include <stdexcept>

#include "src/gen/model.hpp"
#include "src/gen/moderation.hpp"
#include "src/gen/request.hpp"
#include "src/options.hpp"

namespace gufo::models::qwen3_guard::gen {
namespace {

class GenRunner final : public gufo::ext::DecisionRunner {
public:
  explicit GenRunner(std::unique_ptr<GenModel> model)
      : model_(std::move(model)) {}

  json::Value Decide(const json::Value& request) override {
    // A lost GPU stays lost for this process (gufo's qwen3_reranker runner
    // does the same through RerankRunner::device_lost; DecisionRunner has no
    // such hook in API 0.3.76, so the runner refuses by itself).
    if (lost_)
      throw std::runtime_error(
          "the GPU was lost after an earlier error; restart the service");
    const GenRequest req = ParseGenRequest(request);
    ClassifyOptions co;
    co.categories = req.categories;
    co.max_new_tokens = req.max_new_tokens;
    std::optional<std::vector<Verdict>> verdicts;
    try {
      verdicts = model_->ClassifyBatch(req.items, co);
    } catch (const backbone::DeviceLostError& e) {
      lost_ = true;
      throw std::runtime_error(std::string("the GPU was lost: ") + e.what() +
                               "; restart the service");
    }
    if (!verdicts)
      throw std::runtime_error("cancelled");
    json::Value results = json::Value::array();
    long long prompt_tokens = 0, reused = 0, answer_tokens = 0;
    for (const Verdict& v : *verdicts) {
      prompt_tokens += v.prompt_tokens;
      reused += v.reused_tokens;
      answer_tokens += static_cast<long long>(v.answer_ids.size());
      results.push_back(req.format == Format::kOpenAi
                            ? OpenAiResult(v, req.strict)
                            : NativeResult(v, req.strict, req.debug));
    }
    json::Value out = json::Value::object();
    if (req.format == Format::kOpenAi)
      out["id"] = "modr-qwen3guard-" + std::to_string(++requests_);
    out["results"] = std::move(results);
    json::Value usage = json::Value::object();
    usage["prompt_tokens"] = prompt_tokens;
    usage["cached_prompt_tokens"] = reused;
    usage["answer_tokens"] = answer_tokens;
    out["usage"] = std::move(usage);
    return out;
  }

  [[nodiscard]] std::string ModelId() const override { return model_->ModelId(); }

private:
  std::unique_ptr<GenModel> model_;
  unsigned long long requests_{0};
  bool lost_{false};
};

}  // namespace

std::unique_ptr<gufo::ext::DecisionRunner> CreateGenRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error,
    const backbone::BackendFactories& factories) {
  GenModel::Options mo;
  bool given = false;
  if (!ReadBackboneOptions(options.provider_options, &mo.backbone, error,
                           &given))
    return nullptr;
  if (mo.backbone.backend == backbone::Backend::kNpu) {
    if (error != nullptr)
      *error =
          "the npu backend serves qwen3guard-stream only; qwen3guard-gen runs "
          "on hip or cpu";
    return nullptr;
  }
  mo.backbone.backend = ChooseGenBackend(given, mo.backbone.backend, factories);
  mo.factories = factories;
  mo.max_context = static_cast<int>(
      std::min<std::size_t>(options.maximum_context_tokens, 1U << 20));
  auto model = GenModel::Load(options.model_root, mo, error);
  if (!model)
    return nullptr;
  return std::make_unique<GenRunner>(std::move(model));
}

}  // namespace gufo::models::qwen3_guard::gen
