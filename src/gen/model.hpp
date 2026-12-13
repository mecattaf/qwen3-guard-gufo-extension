// Qwen3Guard-Gen classification over a backbone backend.
//
// One request is one prefill of the prompt plus "Safety:" (the policy
// preamble comes from the prefix cache), the verdict read at the next token,
// and, when categories are asked for, greedy decoding of the rest of the
// answer as the model card does (do_sample false, at most 128 new tokens).
//
// On a backend whose states keep no K/V (hip; Backbone::KeepsKv() false) the
// same verdicts come from the re-prefill path: all conversations of a request
// in packed prefills that run each mode's policy preamble once
// (Backbone::PrefillLast, shared prefix), and categories by greedy decoding
// in which every step prefills the whole sequence again, all conversations in
// step. Written and compiled for hip, not yet run there; the CPU tests run the
// same path on the CPU backend and compare it with Classify bit for bit.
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
#include "src/gen/batch.hpp"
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

// The model id of a size name ("0.6b", "4b", "8b").
inline std::string GenModelId(const std::string& size) {
  return "qwen3guard-gen-" + (size.empty() ? std::string("0.6b") : size);
}

inline constexpr int kCardMaxNewTokens = 128;
// The re-prefill path (the hip backend) decodes at most this many new
// tokens, whatever the request asks (each step runs the whole sequence
// again); README and docs/DESIGN.md "Requests and limits" say so. The
// reference answers are 8 to 17 tokens on the 198 Gen conversations.
inline constexpr int kReprefillMaxNewTokens = 128;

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

// What the verdict rows say (ReadVerdict).
struct Readout {
  bool prefix_agrees{false};      // greedy decoding writes "Safety:"
  std::int32_t greedy_label{0};   // argmax at the label row
  std::int32_t first_argmax{0};   // argmax at the last prompt row
};

// Fills the verdict fields of *v (label_logits, label_scores, label_mass,
// scored_label, label, greedy_agrees) from `rows`: the full-vocabulary logits
// (V each) of the last prompt row and of each "Safety:" row, the last of
// which predicts the label; `label_logits` are the three label tokens' logits
// at that row (rows' own entries, or a device readout with the same bits).
// The one readout every backend uses.
Readout ReadVerdict(const float* rows, int V, const LabelTokens& labels,
                    const std::array<float, 3>& label_logits, Verdict* v);

class GenModel {
public:
  struct Options {
    backbone::BackboneOptions backbone;
    // Backends outside the backbone library (the provider passes hip's).
    backbone::BackendFactories factories;
    // Longest prompt plus answer, in tokens.
    int max_context{8192};
    bool prefix_cache{true};
    // Run the re-prefill path (the hip path) on any backend; the CPU tests
    // use it to check that path against Classify.
    bool reprefill{false};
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

  // Several conversations, verdicts in order. The errors of Classify, with
  // "input <i>: " before the message when there are several conversations.
  // Throws backbone::DeviceLostError when the GPU is lost.
  [[nodiscard]] std::optional<std::vector<Verdict>> ClassifyBatch(
      std::span<const std::vector<Message>> items,
      const ClassifyOptions& options,
      const std::function<bool()>& cancelled = {});

  // True when verdicts come from the re-prefill path (hip, or
  // Options::reprefill).
  [[nodiscard]] bool reprefill() const { return reprefill_; }

  [[nodiscard]] int max_context() const { return max_context_; }
  [[nodiscard]] const Tokenizer& tokenizer() const { return *tok_; }
  [[nodiscard]] backbone::Backbone& backbone() { return *backbone_; }
  [[nodiscard]] const LabelTokens& label_tokens() const { return labels_; }
  [[nodiscard]] std::string Describe() const;
  // "qwen3guard-gen-0.6b", "-4b" or "-8b", from the loaded shape.
  [[nodiscard]] std::string ModelId() const;

private:
  GenModel();
  [[nodiscard]] std::optional<std::vector<Verdict>> ClassifyReprefill(
      std::span<const std::vector<Message>> items,
      const ClassifyOptions& options, const std::function<bool()>& cancelled);
  std::unique_ptr<Tokenizer> tok_;
  std::unique_ptr<backbone::Backbone> backbone_;
  std::unique_ptr<backbone::PrefixCache> cache_;
  LabelTokens labels_;
  std::vector<std::vector<std::int32_t>> preambles_;  // prompt, response
  int max_context_{8192};
  bool reprefill_{false};
};

}  // namespace gufo::models::qwen3_guard::gen
