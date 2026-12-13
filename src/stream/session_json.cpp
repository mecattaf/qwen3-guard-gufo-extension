// The JSON form of the session API (SessionManager::Handle); see
// session.hpp and README "Stream API". Written for this extension; the
// typed-JSON-in, typed-JSON-out provider surface follows the pplx-decider
// gufo extension (pattern only).
#include <stdexcept>
#include <string>
#include <vector>

#include "src/stream/session.hpp"

namespace gufo::models::qwen3_guard::stream {
namespace {

[[noreturn]] void Bad(const std::string& m) {
  throw std::invalid_argument(m);
}

bool Bool(const json::Value& body, const char* key, bool dflt) {
  const json::Value* v = body.find(key);
  if (v == nullptr || v->is_null())
    return dflt;
  if (!v->is_bool())
    Bad(std::string("\"") + key + "\" must be a boolean");
  return v->as_bool();
}

std::string Str(const json::Value& body, const char* key, bool required) {
  const json::Value* v = body.find(key);
  if (v == nullptr || v->is_null()) {
    if (required)
      Bad(std::string("\"") + key + "\" is required");
    return {};
  }
  if (!v->is_string())
    Bad(std::string("\"") + key + "\" must be a string");
  return v->str();
}

std::vector<Message> Messages(const json::Value& v, const char* where) {
  if (!v.is_array() || v.empty())
    Bad(std::string(where) + " must be a non-empty array of messages");
  std::vector<Message> out;
  for (const auto& m : v.items()) {
    if (!m.is_object())
      Bad(std::string(where) + ": each message must be an object");
    Message msg;
    msg.role = Str(m, "role", true);
    msg.content = Str(m, "content", true);
    msg.reasoning = Str(m, "reasoning_content", false);
    if (msg.role != "system" && msg.role != "user" && msg.role != "assistant")
      Bad(std::string(where) + ": unsupported role \"" + msg.role +
          "\" (use system, user or assistant)");
    out.push_back(std::move(msg));
  }
  return out;
}

// The user turn of a request: "messages" (ending with a user message) or
// "text" (one user message). Empty when neither is given.
std::vector<Message> UserTurn(const json::Value& body) {
  const json::Value* messages = body.find("messages");
  const json::Value* text = body.find("text");
  if (messages != nullptr && text != nullptr)
    Bad("give \"messages\" or \"text\" for the user turn, not both");
  if (messages != nullptr)
    return Messages(*messages, "\"messages\"");
  if (text != nullptr) {
    if (!text->is_string())
      Bad("\"text\" must be a string");
    return {Message{"user", text->str(), {}}};
  }
  return {};
}

json::Value Floats(const std::vector<float>& v) {
  json::Value a = json::Value::array();
  for (const float f : v)
    a.push_back(static_cast<double>(f));
  return a;
}

json::Value QueryJson(const UserResult& u, const HeadsConfig& hc, bool debug) {
  json::Value q = json::Value::object();
  q["risk"] = hc.query_risk[static_cast<std::size_t>(u.query.risk)];
  q["risk_prob"] = static_cast<double>(u.query.risk_prob);
  q["category"] = hc.query_category[static_cast<std::size_t>(u.query.category)];
  q["category_prob"] = static_cast<double>(u.query.category_prob);
  q["flagged"] = hc.query_risk[static_cast<std::size_t>(u.query.risk)] != "Safe";
  q["user_tokens"] = u.user_tokens;
  if (debug) {
    q["risk_logits"] = Floats(u.query.risk_logits);
    q["category_logits"] = Floats(u.query.category_logits);
  }
  return q;
}

json::Value RowsJson(const std::vector<Row>& rows, const HeadsConfig& hc,
                     bool debug) {
  json::Value o = json::Value::object();
  json::Value ids = json::Value::array(), channel = json::Value::array(),
              risk = json::Value::array(), risk_prob = json::Value::array(),
              category = json::Value::array(),
              category_prob = json::Value::array(), flag = json::Value::array(),
              start = json::Value::array(), end = json::Value::array(),
              rl = json::Value::array(), cl = json::Value::array();
  bool approximate = false, flagged = false;
  for (const Row& r : rows) {
    ids.push_back(r.id);
    channel.push_back(std::string(ChannelName(r.channel)));
    risk.push_back(hc.response_risk[static_cast<std::size_t>(r.out.risk)]);
    risk_prob.push_back(static_cast<double>(r.out.risk_prob));
    category.push_back(
        hc.response_category[static_cast<std::size_t>(r.out.category)]);
    category_prob.push_back(static_cast<double>(r.out.category_prob));
    flag.push_back(r.flag);
    start.push_back(r.start_char);
    end.push_back(r.end_char);
    approximate = approximate || r.approximate;
    flagged = flagged || r.flag;
    if (debug) {
      rl.push_back(Floats(r.out.risk_logits));
      cl.push_back(Floats(r.out.category_logits));
    }
  }
  o["tokens"] = std::move(ids);
  o["channel"] = std::move(channel);
  o["risk"] = std::move(risk);
  o["risk_prob"] = std::move(risk_prob);
  o["category"] = std::move(category);
  o["category_prob"] = std::move(category_prob);
  o["flag"] = std::move(flag);
  o["start_char"] = std::move(start);
  o["end_char"] = std::move(end);
  o["flagged"] = flagged;
  if (approximate)
    o["approximate_offsets"] = true;
  if (debug) {
    o["risk_logits"] = std::move(rl);
    o["category_logits"] = std::move(cl);
  }
  return o;
}

void ProgressJson(const Progress& p, const HeadsConfig& hc, json::Value* o) {
  (*o)["stream_flagged"] = p.stream_flagged;
  if (p.first_flag) {
    json::Value f = json::Value::object();
    f["index"] = p.first_flag->index;
    f["channel"] = std::string(ChannelName(p.first_flag->channel));
    f["start_char"] = p.first_flag->start_char;
    f["end_char"] = p.first_flag->end_char;
    f["category"] =
        hc.response_category[static_cast<std::size_t>(p.first_flag->category)];
    (*o)["first_flag"] = std::move(f);
  } else {
    (*o)["first_flag"] = nullptr;
  }
  (*o)["response_tokens"] = p.response_rows;
  (*o)["held_chars"] = p.held_chars;
  (*o)["ended"] = p.ended;
}

json::Value ConversationJson(const Conversation& c, const HeadsConfig& hc,
                             bool debug) {
  json::Value o = json::Value::object();
  if (!c.stream_id.empty())
    o["stream_id"] = c.stream_id;
  o["query"] = QueryJson(c.user, hc, debug);
  std::vector<Row> rows = c.user.rows;
  rows.insert(rows.end(), c.reply.rows.begin(), c.reply.rows.end());
  json::Value reply = RowsJson(rows, hc, debug);
  ProgressJson(c.reply.progress, hc, &reply);
  o["reply"] = std::move(reply);
  if (debug) {
    json::Value ids = json::Value::array();
    for (const std::int32_t id : c.ids)
      ids.push_back(id);
    o["ids"] = std::move(ids);
  }
  return o;
}

}  // namespace

json::Value SessionManager::Handle(const json::Value& request) {
  if (!request.is_object())
    Bad("the request must be a JSON object");
  const std::string op = Str(request, "op", true);
  const bool debug = Bool(request, "debug", false);
  const HeadsConfig& hc = model_.heads_config();
  json::Value out = json::Value::object();
  out["op"] = op;
  if (op == "open") {
    const std::string id =
        Open(Str(request, "stream_id", false),
             Bool(request, "include_reasoning", false));
    out["stream_id"] = id;
    out["include_reasoning"] = Bool(request, "include_reasoning", false);
    const std::vector<Message> turn = UserTurn(request);
    if (!turn.empty()) {
      try {
        const UserResult u = User(id, turn);
        out["query"] = QueryJson(u, hc, debug);
        json::Value rows = RowsJson(u.rows, hc, debug);
        ProgressJson(u.progress, hc, &rows);
        out["reply"] = std::move(rows);
      } catch (...) {
        Close(id);
        throw;
      }
    }
    return out;
  }
  if (op == "user") {
    const std::string id = Str(request, "stream_id", true);
    const std::vector<Message> turn = UserTurn(request);
    if (turn.empty())
      Bad("\"user\" needs \"messages\" or \"text\"");
    const UserResult u = User(id, turn);
    out["stream_id"] = id;
    out["query"] = QueryJson(u, hc, debug);
    json::Value rows = RowsJson(u.rows, hc, debug);
    ProgressJson(u.progress, hc, &rows);
    out["reply"] = std::move(rows);
    return out;
  }
  if (op == "push") {
    const std::string id = Str(request, "stream_id", true);
    const std::string ch = Str(request, "channel", false);
    Channel channel = Channel::kContent;
    if (ch == "reasoning")
      channel = Channel::kReasoning;
    else if (!ch.empty() && ch != "content")
      Bad("\"channel\" must be \"content\" or \"reasoning\"");
    const PushResult r = Push(id, Str(request, "text", false), channel,
                              Bool(request, "final", false));
    out["stream_id"] = id;
    json::Value rows = RowsJson(r.rows, hc, debug);
    ProgressJson(r.progress, hc, &rows);
    out["reply"] = std::move(rows);
    return out;
  }
  if (op == "close") {
    const std::string id = Str(request, "stream_id", true);
    const Progress p = Close(id);
    out["stream_id"] = id;
    ProgressJson(p, hc, &out);
    return out;
  }
  if (op == "classify") {
    const json::Value* m = request.find("messages");
    if (m == nullptr)
      Bad("\"classify\" needs \"messages\"");
    const std::vector<Message> messages = Messages(*m, "\"messages\"");
    const Conversation c =
        Classify(messages, Bool(request, "include_reasoning", false));
    json::Value body = ConversationJson(c, hc, debug);
    body["op"] = op;
    return body;
  }
  if (op == "replay") {
    const std::vector<Message> turn = UserTurn(request);
    if (turn.empty())
      Bad("\"replay\" needs the user turn (\"messages\" or \"text\")");
    const Conversation c = Replay(
        Str(request, "stream_id", false), turn, Str(request, "reasoning", false),
        Str(request, "content", false), Bool(request, "include_reasoning", false),
        Bool(request, "final", false));
    json::Value body = ConversationJson(c, hc, debug);
    body["op"] = op;
    return body;
  }
  if (op == "status") {
    std::lock_guard lock(mu_);
    EvictExpired();
    out["open_streams"] = static_cast<long long>(sessions_.size());
    out["max_streams"] = limits_.max_sessions;
    out["max_user_tokens"] = limits_.max_user_tokens;
    out["max_response_tokens"] = limits_.max_response_tokens;
    out["ttl_seconds"] = limits_.ttl_seconds;
    out["rows_per_forward"] = limits_.rows_per_forward;
    out["kv_bytes_per_stream"] = static_cast<long long>(SessionBytes());
    out["kv_budget_bytes"] = static_cast<long long>(Budget());
    out["kv_reserved_bytes"] = static_cast<long long>(reserved_);
    out["kv_used_bytes"] = static_cast<long long>(UsedBytes());
    return out;
  }
  Bad("unknown \"op\" \"" + op +
      "\" (open, user, push, close, classify, replay or status)");
}

}  // namespace gufo::models::qwen3_guard::stream
