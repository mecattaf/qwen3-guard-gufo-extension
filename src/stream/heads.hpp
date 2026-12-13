// Qwen3Guard-Stream's two head stacks on the backbone's final hidden rows.
//
// modeling_qwen3_guard.py (Qwen/Qwen3Guard-Stream-0.6B at 74e14791, lines
// 436-466, Apache-2.0; read, not copied): each stack is
//   pre        Linear(hidden -> guard_inner_size), no bias
//   layernorm  Qwen3RMSNorm(guard_inner_size, rms_norm_eps)
//   risk       Linear(guard_inner_size -> num_*risk_level), no bias
//   category   Linear(guard_inner_size -> num_*category), no bias
// applied to the hidden row after model.norm. The query stack
// (query_risk_level_category_pre, ..._layernorm, query_risk_level_head,
// query_category_head) reads the user turn; the response stack
// (risk_level_category_pre, risk_level_category_layernorm, risk_level_head,
// category_head) reads every assistant row. Risk and category are
// independent argmaxes.
//
// Load checks every head tensor's name, dtype (BF16) and shape against the
// safetensors header and the sizes in config.json, and refuses a file with
// tensors that are neither the backbone's nor the heads' (for example a Gen
// checkpoint's lm_head.weight). Arithmetic: FP32 on the BF16 weights, in the
// backbone's fixed summation order (backbone/cpu_ops.hpp), on the host for
// every backend (about 1M parameters per stack).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "src/stream/heads_config.hpp"

namespace gufo::models::qwen3_guard::stream {

enum class Stack { kQuery, kResponse };

struct HeadOutput {
  std::vector<float> risk_logits;      // num_*risk_level
  std::vector<float> category_logits;  // num_*category
  int risk{0};
  int category{0};
  float risk_prob{0};      // softmax maximum
  float category_prob{0};  // softmax maximum
};

class Heads {
public:
  // Reads the eight head tensors of the checkpoint in `model_dir` (one
  // model.safetensors or its shards, backbone/weight_set.hpp). Returns null
  // with *err when a tensor is missing, not BF16, of another shape, or the
  // file holds a tensor this model does not have.
  static std::unique_ptr<Heads> Load(const std::string& model_dir,
                                     int hidden, float eps,
                                     const HeadsConfig& config,
                                     std::string* err);

  [[nodiscard]] const HeadsConfig& config() const { return config_; }
  // One hidden row (hidden floats) through one stack.
  [[nodiscard]] HeadOutput Apply(Stack stack, const float* hidden) const;

private:
  struct StackWeights {
    std::vector<float> pre;    // inner x hidden
    std::vector<float> norm;   // inner
    std::vector<float> risk;   // n_risk x inner
    std::vector<float> cat;    // n_cat x inner
    int n_risk{0}, n_cat{0};
  };
  Heads() = default;
  HeadsConfig config_;
  int hidden_{0};
  float eps_{1e-6F};
  StackWeights query_, response_;
};

}  // namespace gufo::models::qwen3_guard::stream
