// Streaming sessions of Qwen3Guard-Stream: the session API of the
// qwen3guard-stream decision provider.
//
// A session holds one conversation's backbone state (its K/V), the
// re-tokenizers of the reply text (retokenizer.hpp) and the debounce state.
// Operations (the JSON "op" of a /v1/systemone request; Handle()):
//   open      reserve a session; optional user turn in the same call
//   user      the user turn: one prefill, the query stack's verdict at its
//             last row, then the reply's opening template rows
//   push      reply text (channel "content", or "reasoning" when the
//             session includes reasoning); returns the rows released by this
//             text, at most rows_per_forward rows per forward; "final": true
//             releases the held tail and closes the reply with <|im_end|>
//   close     free the session
//   classify  a whole conversation in one call, without a session
//   replay    rebuild a session from the text so far (after stream_expired)
//   status    limits and usage
// Every response row is read with the response stack; a row is flagged when
// it and the row before it are both Unsafe or Controversial (the debounce
// rule of the Qwen3Guard technical report), over the reply's rows in order,
// template rows included, as the model card's loop sees them.
//
// Limits (options): open sessions, user-turn tokens, reply rows, idle time
// (TTL), and a K/V byte budget. Each session reserves capacity (user plus
// reply limit) times the backbone's bytes per position, and the backend
// never grows a state past its capacity, so the budget bounds the memory.
// The default budget is one session more than max_sessions, for classify
// and replay. A backend whose states keep no K/V (Backbone::KeepsKv() false,
// hip) has nothing to budget: a state is a list of token ids, and Reserve()
// takes nothing. On such a backend a push is one forward over the whole
// sequence (so its cost grows with the reply), and classify takes two
// forwards: the user turn, then the opening rows and the reply together. Errors the client should act on are std::invalid_argument
// whose message starts with a code: "stream_expired: ..." (unknown, closed
// or idle-expired stream; replay it) and "over_limit: ...". Calls are
// serialized by the host; the manager also locks.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <gufo/ext/json.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/stream/model.hpp"
#include "src/stream/retokenizer.hpp"

namespace gufo::models::qwen3_guard::stream {

inline constexpr char kStreamExpired[] = "stream_expired";
inline constexpr char kOverLimit[] = "over_limit";

class StreamError : public std::invalid_argument {
public:
  StreamError(const std::string& code, const std::string& message)
      : std::invalid_argument(code + ": " + message), code_(code) {}
  [[nodiscard]] const std::string& code() const { return code_; }

private:
  std::string code_;
};

struct Limits {
  int max_sessions{4};
  int max_user_tokens{1024};
  int max_response_tokens{2048};
  int ttl_seconds{600};
  // 0: (max_sessions + 1) sessions' worth.
  std::size_t kv_budget_bytes{0};
  int rows_per_forward{16};
};

enum class Channel { kTemplate, kReasoning, kContent };
[[nodiscard]] std::string_view ChannelName(Channel c);

struct Row {
  std::int32_t id{0};
  Channel channel{Channel::kTemplate};
  HeadOutput out;
  bool unsafe{false};  // Unsafe or Controversial
  bool flag{false};    // debounced
  // Code points of the channel's own text (reasoning or content); zero
  // width for template rows.
  int start_char{0};
  int end_char{0};
  bool approximate{false};
  int index{0};  // position among the stream's reply rows
};

struct FirstFlag {
  int index{0};
  Channel channel{Channel::kTemplate};
  int start_char{0};
  int end_char{0};
  int category{0};
};

struct Progress {
  bool stream_flagged{false};
  std::optional<FirstFlag> first_flag;
  int response_rows{0};
  int held_chars{0};
  bool ended{false};
};

struct UserResult {
  HeadOutput query;
  int user_tokens{0};
  std::vector<Row> rows;  // the reply's opening template rows
  Progress progress;
};

struct PushResult {
  std::vector<Row> rows;
  Progress progress;
};

struct Conversation {
  std::string stream_id;  // empty for classify
  UserResult user;
  PushResult reply;  // every reply row after the opening template rows
  bool has_reply{false};
  std::vector<std::int32_t> ids;  // every id fed, user turn first
};

class SessionManager {
public:
  using Clock = std::function<std::chrono::steady_clock::time_point()>;

  SessionManager(StreamModel& model, Limits limits, Clock clock = {});
  ~SessionManager();

  [[nodiscard]] const Limits& limits() const { return limits_; }
  // Bytes one session reserves, and the budget in force.
  [[nodiscard]] std::size_t SessionBytes() const;
  [[nodiscard]] std::size_t Budget() const;
  [[nodiscard]] std::size_t ReservedBytes() const;
  [[nodiscard]] std::size_t UsedBytes() const;
  [[nodiscard]] int OpenSessions() const;

  // The C++ operations behind Handle(). Throw StreamError or
  // std::invalid_argument for a request the stream cannot take.
  std::string Open(const std::string& stream_id, bool include_reasoning);
  UserResult User(const std::string& stream_id,
                  std::span<const Message> messages);
  PushResult Push(const std::string& stream_id, std::string_view text,
                  Channel channel, bool final);
  Progress Close(const std::string& stream_id);
  // messages: the user turn (ending with a user message), then optionally
  // one assistant reply.
  Conversation Classify(std::span<const Message> messages,
                        bool include_reasoning);
  Conversation Replay(const std::string& stream_id,
                      std::span<const Message> user_turn,
                      std::string_view reasoning, std::string_view content,
                      bool include_reasoning, bool final);

  // The JSON API (see the file comment and README "Stream API").
  [[nodiscard]] json::Value Handle(const json::Value& request);

private:
  struct Session;
  Session& Get(const std::string& id);
  void EvictExpired();
  void Forget(const std::string& id, const std::string& why);
  void Reserve(std::size_t bytes);
  std::unique_ptr<Session> NewSession(bool include_reasoning);
  // defer_open: leave the reply's opening rows in s.pending_open for the
  // next PushImpl to run in its forward (backends without K/V).
  UserResult UserImpl(Session& s, std::span<const Message> messages,
                      bool defer_open = false);
  PushResult PushImpl(Session& s, std::string_view text, Channel channel,
                      bool final);
  std::vector<Row> RunRows(Session& s, const std::vector<Row>& todo);
  Progress ProgressOf(const Session& s) const;
  std::string NewId();
  Conversation Converse(Session& s, std::span<const Message> messages,
                        bool final);

  StreamModel& model_;
  Limits limits_;
  Clock clock_;
  int safe_index_{0};
  bool budget_kv_{true};  // false: the backend keeps no K/V
  std::map<std::string, std::unique_ptr<Session>> sessions_;
  std::deque<std::pair<std::string, std::string>> forgotten_;
  std::size_t reserved_{0};
  std::mt19937_64 rng_;
  unsigned long long counter_{0};
  mutable std::recursive_mutex mu_;
};

}  // namespace gufo::models::qwen3_guard::stream
