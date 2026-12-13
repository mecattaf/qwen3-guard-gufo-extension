// Qwen3 dense backbone shape, read from a Hugging Face config.json.
//
// Adapted from gufo src/models/qwen3_reranker/config.{hpp,cpp} at 06aea4c2
// (v0.41.0, MIT, gufo contributors): the same fields and reader. Changed: no
// fixed shape here (the backbone runs any Qwen3 dense shape; callers lock the
// shapes they serve), plus max_position_embeddings and the architecture list.
// This header holds no guard types, so other Qwen3 models can reuse it.
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen3_guard::backbone {

struct Config {
  int layers{0};
  int hidden{0};
  int heads{0};
  int kv_heads{0};
  int head_dim{0};
  int inter{0};
  int vocab{0};
  int max_positions{0};
  float eps{1e-6F};
  double rope_theta{1e6};
  bool tied{true};
  std::vector<std::string> architectures;
};

// Parses config.json text. Returns false with *err on malformed JSON or a
// missing or inconsistent dimension.
bool ParseConfig(std::string_view text, Config* cfg, std::string* err);
// Reads <dir>/config.json.
bool ReadConfig(const std::string& dir, Config* cfg, std::string* err);
// True when the architecture list names `arch`.
bool HasArchitecture(const Config& cfg, std::string_view arch);
// The Qwen3-0.6B body shared by Qwen3Guard-Gen-0.6B, Qwen3Guard-Stream-0.6B
// and Qwen3-Reranker-0.6B: 28 layers, hidden 1024, 16/8 heads of 128,
// intermediate 3072.
bool IsQwen3_0_6B(const Config& cfg);
// The shape table of this extension (all heads of 128, vocabulary 151936 is
// not checked here): "0.6b" = 28 layers, hidden 1024, 16/8 heads, inter 3072;
// "4b" = 36, 2560, 32/8, 9728; "8b" = 36, 4096, 32/8, 12288. Empty for any
// other shape.
std::string SizeName(const Config& cfg);
bool IsSupportedSize(const Config& cfg);

}  // namespace gufo::models::qwen3_guard::backbone
