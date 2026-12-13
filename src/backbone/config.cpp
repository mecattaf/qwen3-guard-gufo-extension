// Adapted from gufo src/models/qwen3_reranker/config.cpp at 06aea4c2 (MIT,
// gufo contributors); see config.hpp for what changed.
#include "src/backbone/config.hpp"

#include <exception>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>

namespace gufo::models::qwen3_guard::backbone {

bool ParseConfig(std::string_view text, Config* cfg, std::string* err) {
  auto fail = [&](const std::string& m) {
    if (err != nullptr)
      *err = "config.json: " + m;
    return false;
  };
  try {
    const json::Value v = json::parse(text);
    if (!v.is_object())
      return fail("not an object");
    auto num = [&](const char* key, double dflt) {
      const json::Value* f = v.find(key);
      return (f != nullptr && f->is_number()) ? f->as_double() : dflt;
    };
    cfg->layers = static_cast<int>(num("num_hidden_layers", 0));
    cfg->hidden = static_cast<int>(num("hidden_size", 0));
    cfg->heads = static_cast<int>(num("num_attention_heads", 0));
    cfg->kv_heads =
        static_cast<int>(num("num_key_value_heads", cfg->heads));
    cfg->head_dim = static_cast<int>(
        num("head_dim", cfg->heads > 0 ? cfg->hidden / cfg->heads : 0));
    cfg->inter = static_cast<int>(num("intermediate_size", 0));
    cfg->vocab = static_cast<int>(num("vocab_size", 0));
    cfg->max_positions = static_cast<int>(num("max_position_embeddings", 0));
    cfg->eps = static_cast<float>(num("rms_norm_eps", 1e-6));
    cfg->rope_theta = num("rope_theta", 1e6);
    const json::Value* tie = v.find("tie_word_embeddings");
    cfg->tied = tie != nullptr && tie->is_bool() ? tie->as_bool() : true;
    cfg->architectures.clear();
    if (const json::Value* a = v.find("architectures");
        a != nullptr && a->is_array()) {
      for (const auto& item : a->items())
        if (item.is_string())
          cfg->architectures.push_back(item.str());
    }
    if (const json::Value* rs = v.find("rope_scaling");
        rs != nullptr && !rs->is_null())
      return fail("rope_scaling is not supported");
    if (const json::Value* ab = v.find("attention_bias");
        ab != nullptr && ab->is_bool() && ab->as_bool())
      return fail("attention_bias is not supported");
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  const Config& c = *cfg;
  if (c.layers <= 0 || c.hidden <= 0 || c.heads <= 0 || c.kv_heads <= 0 ||
      c.head_dim <= 0 || c.inter <= 0 || c.vocab <= 0)
    return fail("a model dimension is missing or not positive");
  if (c.heads % c.kv_heads != 0)
    return fail("num_attention_heads is not a multiple of num_key_value_heads");
  if (c.head_dim % 2 != 0)
    return fail("head_dim is odd (RoPE needs pairs)");
  if (!(c.eps > 0.0F) || !(c.rope_theta > 0.0))
    return fail("rms_norm_eps and rope_theta must be positive");
  return true;
}

bool ReadConfig(const std::string& dir, Config* cfg, std::string* err) {
  std::ifstream f(dir + "/config.json", std::ios::binary);
  if (!f) {
    if (err != nullptr)
      *err = "cannot read " + dir + "/config.json";
    return false;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  return ParseConfig(ss.str(), cfg, err);
}

bool HasArchitecture(const Config& cfg, std::string_view arch) {
  for (const auto& a : cfg.architectures)
    if (a == arch)
      return true;
  return false;
}

bool IsQwen3_0_6B(const Config& c) {
  return c.layers == 28 && c.hidden == 1024 && c.heads == 16 &&
         c.kv_heads == 8 && c.head_dim == 128 && c.inter == 3072;
}

std::string SizeName(const Config& c) {
  if (c.head_dim != 128)
    return {};
  struct Row {
    const char* name;
    int layers, hidden, heads, kv_heads, inter;
  };
  static constexpr Row kRows[] = {{"0.6b", 28, 1024, 16, 8, 3072},
                                  {"4b", 36, 2560, 32, 8, 9728},
                                  {"8b", 36, 4096, 32, 8, 12288}};
  for (const Row& r : kRows)
    if (c.layers == r.layers && c.hidden == r.hidden && c.heads == r.heads &&
        c.kv_heads == r.kv_heads && c.inter == r.inter)
      return r.name;
  return {};
}

bool IsSupportedSize(const Config& c) { return !SizeName(c).empty(); }

}  // namespace gufo::models::qwen3_guard::backbone
