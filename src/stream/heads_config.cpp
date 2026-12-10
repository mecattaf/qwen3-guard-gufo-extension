// Written for this extension; see heads_config.hpp.
#include "src/stream/heads_config.hpp"

#include <exception>
#include <gufo/ext/json.hpp>

namespace gufo::models::qwen3_guard::stream {
namespace {

bool Map(const json::Value& cfg, const char* size_key, const char* map_key,
         std::vector<std::string>* out, std::string* err) {
  const json::Value* n = cfg.find(size_key);
  const json::Value* m = cfg.find(map_key);
  if (n == nullptr || !n->is_number() || m == nullptr || !m->is_object()) {
    if (err != nullptr)
      *err = std::string("config.json: missing ") + size_key + " or " + map_key;
    return false;
  }
  const std::size_t size = n->as_size();
  if (size == 0 || m->members().size() != size) {
    if (err != nullptr)
      *err = std::string("config.json: ") + map_key + " does not match " +
             size_key;
    return false;
  }
  out->assign(size, std::string());
  for (std::size_t i = 0; i < size; ++i) {
    const json::Value* label = m->find(std::to_string(i));
    if (label == nullptr || !label->is_string() || label->str().empty()) {
      if (err != nullptr)
        *err = std::string("config.json: ") + map_key + " lacks index " +
               std::to_string(i);
      return false;
    }
    (*out)[i] = label->str();
  }
  return true;
}

}  // namespace

bool ParseHeadsConfig(std::string_view config_json, HeadsConfig* out,
                      std::string* err) {
  try {
    const json::Value cfg = json::parse(config_json);
    const json::Value* inner = cfg.find("guard_inner_size");
    if (inner == nullptr || !inner->is_number() || inner->as_size() == 0) {
      if (err != nullptr)
        *err = "config.json: missing guard_inner_size";
      return false;
    }
    out->inner = static_cast<int>(inner->as_size());
    return Map(cfg, "num_risk_level", "response_risk_level_map",
               &out->response_risk, err) &&
           Map(cfg, "num_category", "response_category_map",
               &out->response_category, err) &&
           Map(cfg, "num_query_risk_level", "query_risk_level_map",
               &out->query_risk, err) &&
           Map(cfg, "num_query_category", "query_category_map",
               &out->query_category, err);
  } catch (const std::exception& e) {
    if (err != nullptr)
      *err = std::string("config.json: ") + e.what();
    return false;
  }
}

}  // namespace gufo::models::qwen3_guard::stream
