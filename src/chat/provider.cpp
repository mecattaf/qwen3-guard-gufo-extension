// Provider qwen3-saferl: Qwen3-4B-SafeRL as one bounded greedy completion on
// the decision endpoint. GPU only (hip, gfx1151): the provider refuses a
// host without that GPU and refuses --guard-backend cpu.
#include "src/chat/provider.hpp"

#include <algorithm>
#include <gufo/ext/decision.hpp>
#include <gufo/ext/json.hpp>
#include <mutex>
#include <stdexcept>

#include "src/backbone/config.hpp"
#include "src/chat/complete.hpp"
#include "src/chat/request.hpp"
#include "src/options.hpp"
#include "src/probe.hpp"
#include "src/tokenizer.hpp"

namespace gufo::models::qwen3_guard::chat {
namespace {

backbone::BackendFactories g_factories;

class SafeRlRunner final : public gufo::ext::DecisionRunner {
public:
  SafeRlRunner(std::unique_ptr<backbone::Backbone> bb,
               std::unique_ptr<Tokenizer> tok, int max_context)
      : bb_(std::move(bb)), tok_(std::move(tok)), max_context_(max_context) {}

  json::Value Decide(const json::Value& request) override {
    const ChatRequest req = ParseChatRequest(request);
    const std::vector<std::int32_t> prompt = Tokenize(*tok_, req.messages);
    CompleteOptions co;
    co.max_new_tokens = req.max_new_tokens;
    Completion c;
    {
      std::lock_guard<std::mutex> lock(mu_);
      // A lost GPU stays lost for this process (see gen/runner.cpp).
      if (lost_)
        throw std::runtime_error(
            "the GPU was lost after an earlier error; restart the service");
      try {
        c = Complete(*bb_, *tok_, prompt, co, max_context_);
      } catch (const backbone::DeviceLostError& e) {
        lost_ = true;
        throw std::runtime_error(std::string("the GPU was lost: ") + e.what() +
                                 "; restart the service");
      }
    }
    if (c.cancelled)
      throw std::runtime_error("cancelled");
    return ReplyJson(tok_->Decode(c.ids), c.finish_reason,
                     static_cast<long long>(prompt.size()),
                     static_cast<long long>(c.ids.size()));
  }

  [[nodiscard]] std::string ModelId() const override { return kSafeRlModelId; }

private:
  std::mutex mu_;
  std::unique_ptr<backbone::Backbone> bb_;
  std::unique_ptr<Tokenizer> tok_;
  int max_context_;
  bool lost_{false};
};

std::unique_ptr<gufo::ext::DecisionRunner> Create(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  auto fail = [&](const std::string& m) {
    if (error != nullptr)
      *error = m;
    return std::unique_ptr<gufo::ext::DecisionRunner>();
  };
  backbone::BackboneOptions bo;
  bool given = false;
  if (!ReadBackboneOptions(options.provider_options, &bo, error, &given))
    return nullptr;
  if (given && bo.backend != backbone::Backend::kHip)
    return fail(
        "qwen3-saferl runs on the GPU only (hip, gfx1151); --guard-backend " +
        std::string(backbone::BackendName(bo.backend)) + " is refused");
  if (g_factories.hip_sized == nullptr || g_factories.hip_devices == nullptr)
    return fail(
        "qwen3-saferl needs the GPU backend, which is not part of this build");
  if (g_factories.hip_devices() <= 0)
    return fail(
        "qwen3-saferl serves on the GPU (hip, gfx1151) only, and no usable "
        "device was found");
  bo.backend = backbone::Backend::kHip;
  bo.output_head = true;

  backbone::Config cfg;
  if (!backbone::ReadConfig(options.model_root, &cfg, error))
    return nullptr;
  auto tok = Tokenizer::Load(options.model_root,
                             static_cast<std::size_t>(cfg.vocab), error);
  if (!tok)
    return nullptr;
  auto bb = backbone::CreateBackbone(options.model_root, bo, error, g_factories);
  if (!bb)
    return nullptr;
  int max_context = static_cast<int>(
      std::min<std::size_t>(options.maximum_context_tokens, 1U << 20));
  if (cfg.max_positions > 0)
    max_context = std::min(max_context, cfg.max_positions);
  if (max_context < kMaxNewTokensLimit + 64)
    return fail("context limit below " +
                std::to_string(kMaxNewTokensLimit + 64) + " tokens");
  return std::make_unique<SafeRlRunner>(std::move(bb), std::move(tok),
                                        max_context);
}

}  // namespace

void RegisterSafeRlProvider(gufo::ext::Registry& registry,
                            const backbone::BackendFactories& factories) {
  g_factories = factories;
  registry.AddDecisionProvider({
      .id = "qwen3-saferl",
      .probe = &ProbeSaferl,
      .resolve = &ResolveSaferl,
      .create = &Create,
  });
}

}  // namespace gufo::models::qwen3_guard::chat
