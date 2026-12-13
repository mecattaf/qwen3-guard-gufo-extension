// Qwen3Guard-Stream's classification heads, as config.json declares them.
//
// modeling_qwen3_guard.py (Qwen/Qwen3Guard-Stream-0.6B at 74e14791, lines
// 436-466) puts two head stacks on the backbone's final hidden row, each a
// Linear(hidden -> guard_inner_size, no bias), an RMSNorm(guard_inner_size,
// rms_norm_eps) and two Linear heads (no bias):
//   response stack  risk_level_category_pre, risk_level_category_layernorm,
//                   risk_level_head (num_risk_level), category_head
//                   (num_category)
//   query stack     query_risk_level_category_pre,
//                   query_risk_level_category_layernorm,
//                   query_risk_level_head (num_query_risk_level),
//                   query_category_head (num_query_category)
// Risk and category are independent argmaxes. The heads and the streaming
// session run in a later release; this reader and the probe come first so the
// interfaces are fixed (docs/DESIGN.md "Stream").
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen3_guard::stream {

struct HeadsConfig {
  int inner{0};
  std::vector<std::string> response_risk;      // index -> label
  std::vector<std::string> response_category;
  std::vector<std::string> query_risk;
  std::vector<std::string> query_category;
};

// Parses the head sizes and the four index-to-label maps; each map must
// cover exactly 0 .. size - 1.
bool ParseHeadsConfig(std::string_view config_json, HeadsConfig* out,
                      std::string* err);

}  // namespace gufo::models::qwen3_guard::stream
