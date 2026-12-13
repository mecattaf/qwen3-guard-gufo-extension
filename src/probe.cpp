// Adapted from gufo src/models/qwen3_reranker/probe.cpp at 06aea4c2 (MIT,
// gufo contributors); see probe.hpp for what changed.
#include "src/probe.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>

#include "src/backbone/config.hpp"
#include "src/backbone/weight_set.hpp"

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
  for (const char* f : {"config.json", "tokenizer.json"}) {
    if (!fs::exists(root / f))
      return Fail(error, std::string("missing ") + f + " in " + root.string());
  }
  if (!backbone::WeightSet::Present(root.string()))
    return Fail(error, "missing model.safetensors (or model.safetensors.index.json "
                       "and its shards) in " +
                           root.string());
  return true;
}

bool HasStreamKeys(const json::Value& raw) {
  for (const char* k : kStreamKeys) {
    const json::Value* v = raw.find(k);
    if (v == nullptr || !v->is_number())
      return false;
  }
  return true;
}

constexpr char kSafeRlMarker[] = "Qwen3-4B-SafeRL";

// The model card names the checkpoint: Qwen3-4B-SafeRL is a plain
// Qwen3ForCausalLM, so its README is the only file of its own. A directory
// name is never evidence.
bool HasSafeRlCard(const fs::path& root) {
  std::string t;
  return Slurp(root / "README.md", &t) &&
         t.find(kSafeRlMarker) != std::string::npos;
}

std::string SupportedSizesText() { return "0.6B, 4B or 8B"; }

}  // namespace

bool ProbeGen(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    backbone::Config cfg;
    json::Value raw;
    if (!ReadConfigAt(root, &cfg, &raw))
      return false;
    return backbone::HasArchitecture(cfg, "Qwen3ForCausalLM") &&
           backbone::IsSupportedSize(cfg) &&
           backbone::WeightSet::Present(root.string()) && HasGenTemplate(root);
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
  if (!backbone::IsSupportedSize(cfg))
    return Fail(error, "unsupported model shape (Qwen3Guard-Gen runs the " +
                           SupportedSizesText() + " shapes only)");
  return true;
}

bool ProbeStream(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    backbone::Config cfg;
    json::Value raw;
    if (!ReadConfigAt(root, &cfg, &raw))
      return false;
    // The 0.6B shape only: the 4B and 8B Stream models belong to
    // ProbeStreamGpu, so no directory is claimed by two providers.
    if (!backbone::HasArchitecture(cfg, "Qwen3ForGuardModel") ||
        !backbone::IsQwen3_0_6B(cfg) ||
        !backbone::WeightSet::Present(root.string()))
      return false;
    return HasStreamKeys(raw);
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

bool ProbeStreamGpu(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    backbone::Config cfg;
    json::Value raw;
    if (!ReadConfigAt(root, &cfg, &raw))
      return false;
    return backbone::HasArchitecture(cfg, "Qwen3ForGuardModel") &&
           (cfg.hidden == 2560 || cfg.hidden == 4096) &&
           backbone::IsSupportedSize(cfg) && HasStreamKeys(raw) &&
           backbone::WeightSet::Present(root.string());
  } catch (const std::exception&) {
    return false;
  }
}

bool ResolveStreamGpu(std::string_view model_root, std::string* error) {
  const fs::path root{std::string(model_root)};
  if (!CheckFiles(root, error))
    return false;
  if (!ProbeStreamGpu(model_root))
    return Fail(error, "not a Qwen3Guard-Stream 4B or 8B checkpoint: " +
                           std::string(model_root));
  return true;
}

bool ProbeSaferl(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    backbone::Config cfg;
    json::Value raw;
    if (!ReadConfigAt(root, &cfg, &raw))
      return false;
    return backbone::HasArchitecture(cfg, "Qwen3ForCausalLM") &&
           backbone::SizeName(cfg) == "4b" && !HasGenTemplate(root) &&
           HasSafeRlCard(root) && backbone::WeightSet::Present(root.string());
  } catch (const std::exception&) {
    return false;
  }
}

bool ResolveSaferl(std::string_view model_root, std::string* error) {
  const fs::path root{std::string(model_root)};
  if (!CheckFiles(root, error))
    return false;
  if (!ProbeSaferl(model_root))
    return Fail(error, "not a Qwen3-4B-SafeRL checkpoint (Qwen3ForCausalLM, "
                       "36 layers, hidden 2560, a README.md naming "
                       "Qwen3-4B-SafeRL, no Qwen3Guard-Gen chat template): " +
                           std::string(model_root));
  return true;
}

}  // namespace gufo::models::qwen3_guard
