// Adapted from gufo src/models/qwen3_reranker/probe.cpp at 06aea4c2 (MIT,
// gufo contributors); see probe.hpp for what changed.
#include "src/probe.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>

#include "src/backbone/config.hpp"

namespace gufo::models::qwen3_guard {
namespace {

namespace fs = std::filesystem;

bool Slurp(const fs::path& p, std::string* out, std::size_t limit = 1 << 20) {
  std::error_code ec;
  const auto size = fs::file_size(p, ec);
  if (ec || size > limit)
    return false;
  std::ifstream f(p, std::ios::binary);
  if (!f)
    return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

bool ReadConfigAt(const fs::path& root, backbone::Config* cfg,
                  json::Value* raw) {
  std::string text;
  if (!Slurp(root / "config.json", &text))
    return false;
  try {
    *raw = json::parse(text);
  } catch (const std::exception&) {
    return false;
  }
  return backbone::ParseConfig(text, cfg, nullptr);
}

constexpr const char* kGenMarkers[] = {"<BEGIN SAFETY POLICY>",
                                       "'Safety: Controversial'"};
constexpr const char* kStreamKeys[] = {"guard_inner_size", "num_risk_level",
                                       "num_category", "num_query_risk_level",
                                       "num_query_category"};

bool HasGenTemplate(const fs::path& root) {
  std::string t;
  if (!Slurp(root / "tokenizer_config.json", &t))
    return false;
  for (const char* m : kGenMarkers)
    if (t.find(m) == std::string::npos)
      return false;
  return true;
}

bool Fail(std::string* error, const std::string& m) {
  if (error != nullptr)
    *error = m;
  return false;
}

bool CheckFiles(const fs::path& root, std::string* error) {
  for (const char* f : {"config.json", "model.safetensors", "tokenizer.json"}) {
    if (!fs::exists(root / f))
      return Fail(error, std::string("missing ") + f + " in " + root.string());
  }
  return true;
}

}  // namespace

bool ProbeGen(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    backbone::Config cfg;
    json::Value raw;
    if (!ReadConfigAt(root, &cfg, &raw))
      return false;
    return backbone::HasArchitecture(cfg, "Qwen3ForCausalLM") &&
           fs::exists(root / "model.safetensors") && HasGenTemplate(root);
  } catch (const std::exception&) {
    return false;
  }
}

bool ResolveGen(std::string_view model_root, std::string* error) {
  const fs::path root{std::string(model_root)};
  if (!CheckFiles(root, error))
    return false;
  backbone::Config cfg;
  std::string err;
  if (!backbone::ReadConfig(root.string(), &cfg, &err))
    return Fail(error, err);
  if (!HasGenTemplate(root))
    return Fail(error, "tokenizer_config.json does not hold the Qwen3Guard-Gen "
                       "chat template");
  if (!backbone::IsQwen3_0_6B(cfg))
    return Fail(error,
                "unsupported model shape (this release runs "
                "Qwen3Guard-Gen-0.6B only)");
  return true;
}

bool ProbeStream(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    backbone::Config cfg;
    json::Value raw;
    if (!ReadConfigAt(root, &cfg, &raw))
      return false;
    if (!backbone::HasArchitecture(cfg, "Qwen3ForGuardModel") ||
        !fs::exists(root / "model.safetensors"))
      return false;
    for (const char* k : kStreamKeys) {
      const json::Value* v = raw.find(k);
      if (v == nullptr || !v->is_number())
        return false;
    }
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool ResolveStream(std::string_view model_root, std::string* error) {
  const fs::path root{std::string(model_root)};
  if (!CheckFiles(root, error))
    return false;
  if (!ProbeStream(model_root))
    return Fail(error, "not a Qwen3Guard-Stream checkpoint: " +
                           std::string(model_root));
  backbone::Config cfg;
  std::string err;
  if (!backbone::ReadConfig(root.string(), &cfg, &err))
    return Fail(error, err);
  if (!backbone::IsQwen3_0_6B(cfg))
    return Fail(error,
                "unsupported model shape (this release runs "
                "Qwen3Guard-Stream-0.6B only)");
  return true;
}

}  // namespace gufo::models::qwen3_guard
