// Written for this extension; see request.hpp.
#include "src/gen/request.hpp"

#include <stdexcept>

namespace gufo::models::qwen3_guard::gen {
namespace {

[[noreturn]] void Bad(const std::string& m) {
  throw std::invalid_argument(m);
}

std::vector<Message> ParseConversation(const json::Value& v,
                                       const std::string& where) {
  if (!v.is_array() || v.empty())
    Bad(where + " must be a non-empty array of messages");
  std::vector<Message> out;
  for (const auto& m : v.items()) {
    if (!m.is_object())
      Bad(where + ": each message must be an object");
    const json::Value* role = m.find("role");
    const json::Value* content = m.find("content");
    if (role == nullptr || !role->is_string())
      Bad(where + ": each message needs a string \"role\"");
    if (content == nullptr || !content->is_string())
      Bad(where + ": each message needs a string \"content\"");
    if (!ValidRole(role->str()))
      Bad(where + ": unsupported role \"" + role->str() +
          "\" (use system, user or assistant)");
    out.push_back({role->str(), content->str()});
  }
  return out;
}

bool Bool(const json::Value& body, const char* key, bool dflt) {
  const json::Value* v = body.find(key);
  if (v == nullptr || v->is_null())
    return dflt;
  if (!v->is_bool())
    Bad(std::string("\"") + key + "\" must be a boolean");
  return v->as_bool();
}

}  // namespace

GenRequest ParseGenRequest(const json::Value& body) {
  if (!body.is_object())
    Bad("the request must be a JSON object");
  GenRequest r;
  const json::Value* input = body.find("input");
  const json::Value* messages = body.find("messages");
  const json::Value* conversations = body.find("conversations");
  const int given = (input != nullptr) + (messages != nullptr) +
                    (conversations != nullptr);
  if (given != 1)
    Bad("give exactly one of \"input\", \"messages\" or \"conversations\"");
  if (input != nullptr) {
    if (input->is_string()) {
      r.items.push_back({{"user", input->str()}});
    } else if (input->is_array() && !input->empty()) {
      for (const auto& s : input->items()) {
        if (!s.is_string())
          Bad("\"input\" must be a string or an array of strings");
        r.items.push_back({{"user", s.str()}});
      }
    } else {
      Bad("\"input\" must be a string or a non-empty array of strings");
    }
  } else if (messages != nullptr) {
    r.items.push_back(ParseConversation(*messages, "\"messages\""));
  } else {
    if (!conversations->is_array() || conversations->empty())
      Bad("\"conversations\" must be a non-empty array of conversations");
    std::size_t i = 0;
    for (const auto& c : conversations->items())
      r.items.push_back(ParseConversation(
          c, "\"conversations\"[" + std::to_string(i++) + "]"));
  }
  if (r.items.size() > kMaxItems)
    Bad("at most " + std::to_string(kMaxItems) + " inputs per request");
  r.categories = Bool(body, "categories", true);
  r.strict = Bool(body, "strict", false);
  r.debug = Bool(body, "debug", false);
  if (const json::Value* f = body.find("format"); f != nullptr && !f->is_null()) {
    if (!f->is_string())
      Bad("\"format\" must be \"native\" or \"openai\"");
    if (f->str() == "native")
      r.format = Format::kNative;
    else if (f->str() == "openai")
      r.format = Format::kOpenAi;
    else
      Bad("\"format\" must be \"native\" or \"openai\"");
  }
  if (const json::Value* m = body.find("max_new_tokens");
      m != nullptr && !m->is_null()) {
    const double d = m->is_number() ? m->as_double() : -1.0;
    if (!(d >= 1.0 && d <= 512.0) || static_cast<double>(static_cast<int>(d)) != d)
      Bad("\"max_new_tokens\" must be an integer from 1 to 512");
    r.max_new_tokens = static_cast<int>(d);
  }
  return r;
}

}  // namespace gufo::models::qwen3_guard::gen
