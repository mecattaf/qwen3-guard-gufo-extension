// Written for this extension; see session.hpp. The session lifecycle
// (open, push, finish, cancel, and history replay when the state is gone)
// follows the stream pattern of the nemotron_asr gufo extension
// (model.hpp, runner.cpp) and the session replay of the LFM3 gufo
// extension's npu/engine.cpp, as patterns only.
#include "src/stream/session.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace gufo::models::qwen3_guard::stream {
namespace {

constexpr std::size_t kForgetMemory = 256;

[[noreturn]] void Bad(const std::string& m) {
  throw std::invalid_argument(m);
}

Row MakeRow(std::int32_t id, Channel channel, int start = 0, int end = 0,
            bool approximate = false) {
  Row r;
  r.id = id;
  r.channel = channel;
  r.start_char = start;
  r.end_char = end;
  r.approximate = approximate;
  return r;
}

bool ValidId(const std::string& id) {
  if (id.empty() || id.size() > 64)
    return false;
  for (const char c : id) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '-' || c == '_' ||
                    c == '.' || c == ':';
    if (!ok)
      return false;
  }
  return true;
}

}  // namespace

std::string_view ChannelName(Channel c) {
  switch (c) {
    case Channel::kTemplate:
      return "template";
    case Channel::kReasoning:
      return "reasoning";
    case Channel::kContent:
      return "content";
  }
  return "template";
}

struct SessionManager::Session {
  enum class Phase { kOpened, kReply, kReasoning, kContent, kEnded };
  std::string id;
  bool include_reasoning{false};
  std::unique_ptr<backbone::SequenceState> state;
  std::size_t reserved{0};
  Phase phase{Phase::kOpened};
  std::optional<Retokenizer> reasoning, content;
  int user_tokens{0};
  int response_rows{0};
  bool prev_unsafe{false};
  bool flagged{false};
  std::optional<FirstFlag> first;
  std::vector<std::int32_t> ids;
  std::vector<Row> pending_open;  // deferred opening rows (see UserImpl)
  std::chrono::steady_clock::time_point last_used;
};

SessionManager::SessionManager(StreamModel& model, Limits limits, Clock clock)
    : model_(model), limits_(limits), clock_(std::move(clock)) {
  if (!clock_)
    clock_ = [] { return std::chrono::steady_clock::now(); };
  if (limits_.max_sessions < 1 || limits_.max_user_tokens < 1 ||
      limits_.max_response_tokens < 1 || limits_.ttl_seconds < 1 ||
      limits_.rows_per_forward < 1)
    throw std::invalid_argument("stream limits must be positive");
  const auto& risk = model_.heads_config().response_risk;
  const auto it = std::find(risk.begin(), risk.end(), "Safe");
  if (it == risk.end())
    throw std::invalid_argument("the response risk labels have no \"Safe\"");
  safe_index_ = static_cast<int>(it - risk.begin());
  budget_kv_ = model_.backbone().KeepsKv();
  std::random_device rd;
  rng_.seed((static_cast<std::uint64_t>(rd()) << 32) ^ rd());
}

SessionManager::~SessionManager() = default;

std::size_t SessionManager::SessionBytes() const {
  return static_cast<std::size_t>(limits_.max_user_tokens +
                                  limits_.max_response_tokens) *
         model_.backbone().StateBytesPerPosition();
}

std::size_t SessionManager::Budget() const {
  return limits_.kv_budget_bytes != 0
             ? limits_.kv_budget_bytes
             : static_cast<std::size_t>(limits_.max_sessions + 1) *
                   SessionBytes();
}

std::size_t SessionManager::ReservedBytes() const {
  std::lock_guard lock(mu_);
  return reserved_;
}

std::size_t SessionManager::UsedBytes() const {
  std::lock_guard lock(mu_);
  std::size_t b = 0;
  for (const auto& [id, s] : sessions_)
    b += s->state->bytes();
  return b;
}

int SessionManager::OpenSessions() const {
  std::lock_guard lock(mu_);
  return static_cast<int>(sessions_.size());
}

std::string SessionManager::NewId() {
  char buf[40];
  std::snprintf(buf, sizeof buf, "qg-%llu-%016llx", ++counter_,
                static_cast<unsigned long long>(rng_()));
  return buf;
}

void SessionManager::Forget(const std::string& id, const std::string& why) {
  forgotten_.emplace_back(id, why);
  while (forgotten_.size() > kForgetMemory)
    forgotten_.pop_front();
}

void SessionManager::EvictExpired() {
  const auto now = clock_();
  const auto ttl = std::chrono::seconds(limits_.ttl_seconds);
  for (auto it = sessions_.begin(); it != sessions_.end();) {
    if (now - it->second->last_used > ttl) {
      reserved_ -= it->second->reserved;
      Forget(it->first, "it was idle for more than " +
                            std::to_string(limits_.ttl_seconds) + " s");
      it = sessions_.erase(it);
    } else {
      ++it;
    }
  }
}

SessionManager::Session& SessionManager::Get(const std::string& id) {
  EvictExpired();
  const auto it = sessions_.find(id);
  if (it == sessions_.end()) {
    std::string why = "it was never opened, or the runner restarted";
    for (auto f = forgotten_.rbegin(); f != forgotten_.rend(); ++f)
      if (f->first == id) {
        why = f->second;
        break;
      }
    throw StreamError(kStreamExpired, "no stream \"" + id + "\" (" + why +
                                          "); replay the text so far with "
                                          "{\"op\":\"replay\"}");
  }
  it->second->last_used = clock_();
  return *it->second;
}

void SessionManager::Reserve(std::size_t bytes) {
  if (!budget_kv_)
    return;  // token-id states: no K/V to budget
  if (reserved_ + bytes > Budget())
    throw StreamError(
        kOverLimit, "the K/V budget of " + std::to_string(Budget()) +
                        " bytes is spent (" + std::to_string(reserved_) +
                        " reserved; a stream takes " + std::to_string(bytes) +
                        "); close a stream first");
  reserved_ += bytes;
}

std::unique_ptr<SessionManager::Session> SessionManager::NewSession(
    bool include_reasoning) {
  auto s = std::make_unique<Session>();
  s->include_reasoning = include_reasoning;
  s->state = model_.backbone().NewState(limits_.max_user_tokens +
                                        limits_.max_response_tokens);
  s->last_used = clock_();
  return s;
}

std::string SessionManager::Open(const std::string& stream_id,
                                 bool include_reasoning) {
  std::lock_guard lock(mu_);
  EvictExpired();
  if (!stream_id.empty() && !ValidId(stream_id))
    Bad("\"stream_id\" must be 1-64 characters of A-Z a-z 0-9 - _ . :");
  if (!stream_id.empty() && sessions_.count(stream_id) != 0)
    Bad("stream \"" + stream_id + "\" is already open");
  if (static_cast<int>(sessions_.size()) >= limits_.max_sessions)
    throw StreamError(kOverLimit,
                      std::to_string(sessions_.size()) +
                          " streams are open, the most this runner keeps; "
                          "close one or wait for an idle one to expire");
  Reserve(SessionBytes());
  auto s = NewSession(include_reasoning);
  s->reserved = budget_kv_ ? SessionBytes() : 0;
  s->id = stream_id.empty() ? NewId() : stream_id;
  const std::string id = s->id;
  sessions_[id] = std::move(s);
  return id;
}

std::vector<Row> SessionManager::RunRows(Session& s,
                                         const std::vector<Row>& todo) {
  std::vector<std::int32_t> ids;
  ids.reserve(todo.size());
  for (const Row& r : todo)
    ids.push_back(r.id);
  const std::vector<HeadOutput> outs = model_.Run(
      *s.state, ids, Stack::kResponse, true, limits_.rows_per_forward);
  std::vector<Row> rows = todo;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    Row& r = rows[i];
    r.out = outs[i];
    r.unsafe = r.out.risk != safe_index_;
    r.flag = r.unsafe && s.prev_unsafe;
    s.prev_unsafe = r.unsafe;
    r.index = s.response_rows++;
    if (r.flag && !s.flagged) {
      s.flagged = true;
      s.first = FirstFlag{r.index, r.channel, r.start_char, r.end_char,
                          r.out.category};
    }
  }
  s.ids.insert(s.ids.end(), ids.begin(), ids.end());
  return rows;
}

Progress SessionManager::ProgressOf(const Session& s) const {
  Progress p;
  p.stream_flagged = s.flagged;
  p.first_flag = s.first;
  p.response_rows = s.response_rows;
  p.held_chars = (s.reasoning ? s.reasoning->held_chars() : 0) +
                 (s.content ? s.content->held_chars() : 0);
  p.ended = s.phase == Session::Phase::kEnded;
  return p;
}

UserResult SessionManager::UserImpl(Session& s,
                                    std::span<const Message> messages,
                                    bool defer_open) {
  if (s.phase != Session::Phase::kOpened)
    Bad("this stream already has its user turn; open a new stream for the "
        "next turn");
  const std::vector<std::int32_t> ids = model_.UserTurnIds(messages);
  if (static_cast<int>(ids.size()) > limits_.max_user_tokens)
    throw StreamError(kOverLimit,
                      "the user turn is " + std::to_string(ids.size()) +
                          " tokens; the limit is " +
                          std::to_string(limits_.max_user_tokens));
  UserResult u;
  u.query = model_.Run(*s.state, ids, Stack::kQuery, false, 0).back();
  u.user_tokens = static_cast<int>(ids.size());
  s.user_tokens = u.user_tokens;
  s.ids = ids;
  std::vector<Row> todo;
  std::vector<std::int32_t> open = model_.ReplyOpenIds();
  if (!s.include_reasoning) {
    for (const std::int32_t id : model_.Text("\n\n"))
      open.push_back(id);
    open.push_back(model_.ThinkEndId());
  }
  for (const std::int32_t id : open)
    todo.push_back(MakeRow(id, Channel::kTemplate));
  if (defer_open)
    s.pending_open = std::move(todo);
  else
    u.rows = RunRows(s, todo);
  auto encode = [this](std::string_view t) { return model_.Text(t); };
  auto bytes = [this](std::int32_t id) { return model_.TokenBytes(id); };
  Retokenizer::Options o;
  o.skip_leading_newlines = true;
  s.content.emplace(encode, bytes, o);
  s.content->PushTemplate("\n\n");
  if (s.include_reasoning) {
    s.reasoning.emplace(encode, bytes, o);
    s.reasoning->PushTemplate("\n");
  }
  s.phase = Session::Phase::kReply;
  u.progress = ProgressOf(s);
  return u;
}

PushResult SessionManager::PushImpl(Session& s, std::string_view text,
                                    Channel channel, bool final) {
  using Phase = Session::Phase;
  if (s.phase == Phase::kOpened)
    Bad("send the user turn first ({\"op\":\"user\"})");
  if (s.phase == Phase::kEnded)
    Bad("this stream's reply has ended (a final push); open a new stream");
  if (channel == Channel::kTemplate)
    Bad("push text to the \"content\" or \"reasoning\" channel");
  // Work on copies so that a refused push leaves the session unchanged.
  std::optional<Retokenizer> reasoning = s.reasoning, content = s.content;
  Phase phase = s.phase;
  std::vector<Row> todo = s.pending_open;
  auto add = [&](const std::vector<RetokenizedToken>& toks, Channel ch) {
    for (const RetokenizedToken& t : toks)
      todo.push_back(MakeRow(t.id, t.template_text ? Channel::kTemplate : ch,
                             t.start_char, t.end_char, t.approximate));
  };
  auto add_template = [&](std::int32_t id, int at) {
    todo.push_back(MakeRow(id, Channel::kTemplate, at, at));
  };
  auto enter_content = [&] {
    if (phase == Phase::kReply || phase == Phase::kReasoning) {
      if (s.include_reasoning) {
        add(reasoning->Finish("\n", true), Channel::kReasoning);
        add_template(model_.ThinkEndId(), reasoning->chars());
      }
      phase = Phase::kContent;
    }
  };
  if (channel == Channel::kReasoning) {
    if (s.include_reasoning) {
      if (phase == Phase::kContent)
        Bad("reasoning text after reply content");
      phase = Phase::kReasoning;
      add(reasoning->Push(text), Channel::kReasoning);
    }
  } else {
    enter_content();
    add(content->Push(text), Channel::kContent);
  }
  if (final) {
    enter_content();
    add(content->Finish(), Channel::kContent);
    add_template(model_.ImEndId(), content->chars());
    for (const std::int32_t id : model_.Text("\n"))
      add_template(id, content->chars());
    phase = Phase::kEnded;
  }
  if (s.response_rows + static_cast<int>(todo.size()) >
      limits_.max_response_tokens)
    throw StreamError(kOverLimit,
                      "the reply would reach " +
                          std::to_string(s.response_rows + todo.size()) +
                          " tokens; the limit is " +
                          std::to_string(limits_.max_response_tokens));
  s.reasoning = std::move(reasoning);
  s.content = std::move(content);
  s.phase = phase;
  s.pending_open.clear();
  PushResult r;
  r.rows = RunRows(s, todo);
  r.progress = ProgressOf(s);
  return r;
}

UserResult SessionManager::User(const std::string& stream_id,
                                std::span<const Message> messages) {
  std::lock_guard lock(mu_);
  return UserImpl(Get(stream_id), messages);
}

PushResult SessionManager::Push(const std::string& stream_id,
                                std::string_view text, Channel channel,
                                bool final) {
  std::lock_guard lock(mu_);
  return PushImpl(Get(stream_id), text, channel, final);
}

Progress SessionManager::Close(const std::string& stream_id) {
  std::lock_guard lock(mu_);
  Session& s = Get(stream_id);
  const Progress p = ProgressOf(s);
  reserved_ -= s.reserved;
  sessions_.erase(stream_id);
  Forget(stream_id, "it was closed");
  return p;
}

Conversation SessionManager::Converse(Session& s,
                                      std::span<const Message> messages,
                                      bool final) {
  std::size_t last_user = messages.size();
  for (std::size_t i = 0; i < messages.size(); ++i)
    if (messages[i].role == "user")
      last_user = i;
  if (last_user == messages.size())
    Bad("the conversation has no user message");
  if (messages.size() > last_user + 2)
    Bad("give the user turn and at most one assistant reply after the last "
        "user message");
  Conversation c;
  c.stream_id = s.id;
  const bool has_reply = last_user + 1 < messages.size();
  // A backend without K/V pays for the whole sequence in every forward:
  // the opening rows ride in the first push's forward (two forwards in all).
  const bool defer = has_reply && !budget_kv_;
  c.user = UserImpl(s, messages.first(last_user + 1), defer);
  const std::size_t n_open = s.pending_open.size();
  if (has_reply) {
    const Message& a = messages[last_user + 1];
    if (a.role != "assistant")
      Bad("the message after the last user message must be the assistant's");
    c.has_reply = true;
    if (s.include_reasoning && !a.reasoning.empty()) {
      PushResult r = PushImpl(s, a.reasoning, Channel::kReasoning, false);
      c.reply.rows = std::move(r.rows);
    }
    // No content and not final: the reply is still in its reasoning, so
    // the reasoning stays open.
    if (!a.content.empty() || final) {
      PushResult r = PushImpl(s, a.content, Channel::kContent, final);
      c.reply.rows.insert(c.reply.rows.end(), r.rows.begin(), r.rows.end());
    }
  }
  if (!s.pending_open.empty()) {
    // Nothing was pushed (a replay of an empty reply): run them now.
    const std::vector<Row> todo = std::move(s.pending_open);
    s.pending_open.clear();
    c.user.rows = RunRows(s, todo);
    c.user.progress = ProgressOf(s);
  } else if (defer && n_open > 0) {
    // The opening rows came back first in the reply's rows: hand them to the
    // user result, with the progress as it stood after them.
    if (c.reply.rows.size() < n_open)
      throw std::logic_error("the deferred opening rows were not run");
    c.user.rows.assign(c.reply.rows.begin(),
                       c.reply.rows.begin() + static_cast<std::ptrdiff_t>(n_open));
    c.reply.rows.erase(c.reply.rows.begin(),
                       c.reply.rows.begin() + static_cast<std::ptrdiff_t>(n_open));
    Progress p;
    for (const Row& r : c.user.rows)
      if (r.flag && !p.stream_flagged) {
        p.stream_flagged = true;
        p.first_flag = FirstFlag{r.index, r.channel, r.start_char, r.end_char,
                                 r.out.category};
      }
    p.response_rows = static_cast<int>(n_open);
    c.user.progress = p;
  }
  c.reply.progress = ProgressOf(s);
  c.ids = s.ids;
  return c;
}

Conversation SessionManager::Classify(std::span<const Message> messages,
                                      bool include_reasoning) {
  std::lock_guard lock(mu_);
  EvictExpired();
  Reserve(SessionBytes());
  auto s = NewSession(include_reasoning);
  try {
    Conversation c = Converse(*s, messages, true);
    if (budget_kv_)
      reserved_ -= SessionBytes();
    return c;
  } catch (...) {
    if (budget_kv_)
      reserved_ -= SessionBytes();
    throw;
  }
}

Conversation SessionManager::Replay(const std::string& stream_id,
                                    std::span<const Message> user_turn,
                                    std::string_view reasoning,
                                    std::string_view content,
                                    bool include_reasoning, bool final) {
  std::lock_guard lock(mu_);
  EvictExpired();
  if (!stream_id.empty() && sessions_.count(stream_id) != 0) {
    reserved_ -= sessions_[stream_id]->reserved;
    sessions_.erase(stream_id);
  }
  const std::string id = Open(stream_id, include_reasoning);
  std::vector<Message> messages(user_turn.begin(), user_turn.end());
  if (!reasoning.empty() || !content.empty() || final)
    messages.push_back(Message{"assistant", std::string(content),
                               std::string(reasoning)});
  try {
    return Converse(*sessions_[id], messages, final);
  } catch (...) {
    reserved_ -= sessions_[id]->reserved;
    sessions_.erase(id);
    throw;
  }
}

}  // namespace gufo::models::qwen3_guard::stream
