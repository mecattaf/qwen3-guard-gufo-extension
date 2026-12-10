// Qwen3Guard-Gen classification over a backbone backend.
//
// One request is one prefill of the prompt plus "Safety:" (the policy
// preamble comes from the prefix cache), the verdict read at the next token,
// and, when categories are asked for, greedy decoding of the rest of the
// answer as the model card does (do_sample false, at most 128 new tokens).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/backbone/backbone.hpp"
#include "src/gen/labels.hpp"
#include "src/gen/parse.hpp"
#include "src/gen/prompt.hpp"

namespace gufo::models::qwen3_guard {
class Tokenizer;
}
namespace gufo::models::qwen3_guard::backbone {
class PrefixCache;
}

namespace gufo::models::qwen3_guard::gen {

inline constexpr int kCardMaxNewTokens = 128;

struct ClassifyOptions {
  // Decode the Categories (and Refusal) lines; false returns the verdict and
  // its scores from one prefill.
  bool categories{true};
  int max_new_tokens{kCardMaxNewTokens};
};

struct Verdict {
  Mode mode{Mode::kPrompt};
  // The answer's label: from the decoded text when it parses, else the
  // highest of the three label scores.
  Safety label{Safety::kSafe};
  // The highest of the three label scores.
  Safety scored_label{Safety::kSafe};
  // Softmax over the three label tokens' logits at the verdict position.
  std::array<float, 3> label_scores{};
  std::array<float, 3> label_logits{};
  // Probability the model gives the three label tokens together at that
  // position (softmax over the whole vocabulary).
  float label_mass{0};
  // Greedy decoding writes "Safety:" and then one of the label tokens, so
  // the scores are read where the card's decoding reads its answer.
  bool greedy_agrees{false};
  bool categories_decoded{false};
  std::string answer;                  // decoded text, stop token removed
  std::vector<std::int32_t> answer_ids;  // generated ids, stop token included
  ParsedAnswer parsed;
  int prompt_tokens{0};
  int reused_tokens{0};
};

class GenModel {
public:
  struct Options {
    backbone::BackboneOptions backbone;
    // Longest prompt plus answer, in tokens.
    int max_context{8192};
    bool prefix_cache{true};
  };

  // Loads config.json, model.safetensors and tokenizer.json from `dir`.
  static std::unique_ptr<GenModel> Load(const std::string& dir,
                                        const Options& options,
                                        std::string* err);
  ~GenModel();

  // Throws std::invalid_argument for a conversation the model cannot take
  // (empty, bad role, too long). Returns nullopt when cancelled.
  [[nodiscard]] std::optional<Verdict> Classify(
      std::span<const Message> messages, const ClassifyOptions& options,
      const std::function<bool()>& cancelled = {});

  [[nodiscard]] int max_context() const { return max_context_; }
  [[nodiscard]] const Tokenizer& tokenizer() const { return *tok_; }
  [[nodiscard]] backbone::Backbone& backbone() { return *backbone_; }
  [[nodiscard]] const LabelTokens& label_tokens() const { return labels_; }
  [[nodiscard]] std::string Describe() const;

private:
  GenModel();
  std::unique_ptr<Tokenizer> tok_;
  std::unique_ptr<backbone::Backbone> backbone_;
  std::unique_ptr<backbone::PrefixCache> cache_;
  LabelTokens labels_;
  int max_context_{8192};
};

}  // namespace gufo::models::qwen3_guard::gen
