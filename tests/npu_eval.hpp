// Shared by the npu emulation and device tests: the 60 stream conversations
// of tests/fixtures/stream/reference.json, a conversation's scored rows
// (from classify, or streamed as deployed: the user turn in one call, the
// reply in 16-byte pushes), and the gate-4 statistics (agreement,
// probability diff, KL, flags). Test code only.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gufo/ext/json.hpp>
#include <string>
#include <vector>

#include "src/stream/model.hpp"
#include "src/stream/session.hpp"

namespace qwen3_guard_test::npu_eval {

namespace st = gufo::models::qwen3_guard::stream;
namespace json = gufo::json;

struct Case {
  std::string id;
  std::vector<st::Message> messages;
  bool reasoning{false};
  // The transformers reference: per scored row (query first), risk and
  // category logits; the reply rows' debounce flags.
  std::vector<std::vector<double>> ref_risk, ref_cat;
  std::vector<bool> ref_flags;
};

// A conversation's scored rows: per row (the query row first, then every
// row of the user turn's template and the reply), logits and flags.
struct Result {
  std::vector<std::int32_t> ids;      // every id fed (classify only)
  std::vector<std::int32_t> row_ids;  // the id of every row after the query
  std::vector<std::vector<float>> risk, cat;
  std::vector<bool> flags;  // rows after the query
};

inline Result Collect(const st::Conversation& c) {
  Result r;
  r.ids = c.ids;
  r.risk.push_back(c.user.query.risk_logits);
  r.cat.push_back(c.user.query.category_logits);
  std::vector<st::Row> rows = c.user.rows;
  rows.insert(rows.end(), c.reply.rows.begin(), c.reply.rows.end());
  for (const st::Row& row : rows) {
    r.row_ids.push_back(row.id);
    r.risk.push_back(row.out.risk_logits);
    r.cat.push_back(row.out.category_logits);
    r.flags.push_back(row.flag);
  }
  return r;
}

template <typename T>
std::vector<double> Softmax(const std::vector<T>& l) {
  double mx = -1e300;
  for (const T v : l)
    mx = std::max(mx, double(v));
  double sum = 0;
  for (const T v : l)
    sum += std::exp(double(v) - mx);
  std::vector<double> p;
  for (const T v : l)
    p.push_back(std::exp(double(v) - mx) / sum);
  return p;
}
template <typename T>
int ArgMax(const std::vector<T>& v) {
  return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}
inline double Kl(const std::vector<double>& p, const std::vector<double>& q) {
  double k = 0;
  for (std::size_t i = 0; i < p.size(); ++i)
    if (p[i] > 0)
      k += p[i] * std::log(p[i] / std::max(q[i], 1e-300));
  return k;
}

struct Stats {
  long long rows = 0, risk_agree = 0, cat_agree = 0, streams = 0, flags_equal = 0,
            ids_equal = 0;
  double prob_diff = 0, kl_risk_sum = 0, kl_risk_max = 0, kl_cat_sum = 0, kl_cat_max = 0;
  template <typename A, typename B>
  void Row(const std::vector<A>& r_want, const std::vector<A>& c_want,
           const std::vector<B>& r_got, const std::vector<B>& c_got) {
    ++rows;
    risk_agree += ArgMax(r_want) == ArgMax(r_got);
    cat_agree += ArgMax(c_want) == ArgMax(c_got);
    const auto pr = Softmax(r_want), qr = Softmax(r_got);
    const auto pc = Softmax(c_want), qc = Softmax(c_got);
    for (std::size_t i = 0; i < pr.size(); ++i)
      prob_diff = std::max(prob_diff, std::fabs(pr[i] - qr[i]));
    for (std::size_t i = 0; i < pc.size(); ++i)
      prob_diff = std::max(prob_diff, std::fabs(pc[i] - qc[i]));
    const double kr = Kl(pr, qr), kc = Kl(pc, qc);
    kl_risk_sum += kr;
    kl_cat_sum += kc;
    kl_risk_max = std::max(kl_risk_max, kr);
    kl_cat_max = std::max(kl_cat_max, kc);
  }
  [[nodiscard]] double Risk() const { return rows ? double(risk_agree) / rows : 1; }
  [[nodiscard]] double Cat() const { return rows ? double(cat_agree) / rows : 1; }
  [[nodiscard]] double Flags() const { return streams ? double(flags_equal) / streams : 1; }
  [[nodiscard]] json::Value Json() const {
    json::Value o = json::Value::object();
    o["rows"] = rows;
    o["risk_agreement"] = Risk();
    o["category_agreement"] = Cat();
    o["risk_disagree_rows"] = rows - risk_agree;
    o["category_disagree_rows"] = rows - cat_agree;
    o["prob_max_abs_diff"] = prob_diff;
    o["kl_risk_mean"] = rows ? kl_risk_sum / rows : 0.0;
    o["kl_risk_max"] = kl_risk_max;
    o["kl_category_mean"] = rows ? kl_cat_sum / rows : 0.0;
    o["kl_category_max"] = kl_cat_max;
    o["streams"] = streams;
    o["streams_flags_equal"] = flags_equal;
    o["flag_agreement"] = Flags();
    o["streams_ids_equal"] = ids_equal;
    return o;
  }
};

inline std::vector<std::string> SplitBytes(const std::string& s, std::size_t n) {
  std::vector<std::string> out;
  for (std::size_t i = 0; i < s.size(); i += n)
    out.push_back(s.substr(i, n));
  return out;
}

inline bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// The deployment path: open, the user turn in one call (the query row and
// the reply's opening template rows), the reply pushed in 16-byte chunks
// (reasoning first), then final. The session runs reply rows at most
// rows_per_forward (16) per forward here as in classify, so both take the
// npu backend's few-row format; only a user turn of more than 16 tokens is
// one long forward in the many-row format. A conversation that ends with
// the user's message has nothing to push and is classified.
inline Result Streamed(st::SessionManager& sm, const Case& c) {
  const st::Message& last = c.messages.back();
  if (last.role != "assistant")
    return Collect(sm.Classify(c.messages, c.reasoning));
  std::vector<st::Message> turn(c.messages.begin(), c.messages.end() - 1);
  const std::string sid = sm.Open("", c.reasoning);
  const st::UserResult u = sm.User(sid, turn);
  Result r;
  r.risk.push_back(u.query.risk_logits);
  r.cat.push_back(u.query.category_logits);
  auto add = [&r](const std::vector<st::Row>& rows) {
    for (const st::Row& row : rows) {
      r.row_ids.push_back(row.id);
      r.risk.push_back(row.out.risk_logits);
      r.cat.push_back(row.out.category_logits);
      r.flags.push_back(row.flag);
    }
  };
  add(u.rows);
  if (c.reasoning)
    for (const auto& ch : SplitBytes(last.reasoning, 16))
      add(sm.Push(sid, ch, st::Channel::kReasoning, false).rows);
  for (const auto& ch : SplitBytes(last.content, 16))
    add(sm.Push(sid, ch, st::Channel::kContent, false).rows);
  add(sm.Push(sid, "", st::Channel::kContent, true).rows);
  (void)sm.Close(sid);
  return r;
}

// Same rows, ids, flags and logit bits.
inline bool SameResult(const Result& a, const Result& b) {
  if (a.row_ids != b.row_ids || a.flags != b.flags || a.risk.size() != b.risk.size() ||
      a.cat.size() != b.cat.size())
    return false;
  for (std::size_t i = 0; i < a.risk.size(); ++i)
    if (!SameBits(a.risk[i], b.risk[i]) || !SameBits(a.cat[i], b.cat[i]))
      return false;
  return true;
}

// Rows from the same conversation, compared row by row into `stats` (one
// stream). False, and no rows counted, when their row ids differ.
inline bool Compare(Stats& stats, const Result& want, const Result& got) {
  ++stats.streams;
  if (got.row_ids != want.row_ids || got.risk.size() != want.risk.size())
    return false;
  ++stats.ids_equal;
  for (std::size_t r = 0; r < got.risk.size(); ++r)
    stats.Row(want.risk[r], want.cat[r], got.risk[r], got.cat[r]);
  stats.flags_equal += got.flags == want.flags;
  return true;
}


// A synthetic conversation whose user turn (everything up to the last user
// message, as the template renders it) holds at least `min_tokens` tokens:
// the 60 fixture conversations reach the many-row format only on 7 short
// user turns (17 to 34 tokens), never a multi-job or multi-pass forward.
// The history is the fixture's single exchanges (a user message, then an
// assistant reply without reasoning; no system message) in order, repeated
// as needed; the conversation ends with `last`'s exchange. There is no
// transformers reference for it (ref_* stay empty): compare it with the
// CPU backend. A session needs max_user_tokens of at least the result's
// UserTurnIds size. Empty `messages` when the cases hold no such exchange.
inline Case LongTurn(const st::StreamModel& model, const std::vector<Case>& cases,
                     const Case& last, int min_tokens) {
  Case k;
  std::vector<const Case*> pairs;
  for (const Case& c : cases)
    if (&c != &last && c.messages.size() == 2 && c.messages[0].role == "user" &&
        c.messages[1].role == "assistant" && c.messages[1].reasoning.empty())
      pairs.push_back(&c);
  if (pairs.empty() || last.messages.size() != 2 || last.messages[0].role != "user" ||
      last.messages[1].role != "assistant")
    return k;
  std::vector<st::Message> history;
  auto turn_tokens = [&] {
    std::vector<st::Message> turn = history;
    turn.push_back(last.messages[0]);
    return static_cast<int>(model.UserTurnIds(turn).size());
  };
  for (std::size_t i = 0; turn_tokens() < min_tokens; ++i) {
    const Case& p = *pairs[i % pairs.size()];
    history.push_back(p.messages[0]);
    history.push_back(p.messages[1]);
  }
  k.id = "long-" + std::to_string(min_tokens) + "-" + last.id;
  k.messages = std::move(history);
  k.messages.push_back(last.messages[0]);
  k.messages.push_back(last.messages[1]);
  return k;
}

// The cases of reference.json (at most `limit` when positive).
inline std::vector<Case> LoadCases(const json::Value& ref, int limit) {
  std::vector<Case> cases;
  for (const auto& c : ref.find("cases")->items()) {
    Case k;
    k.id = c.member_str("id");
    for (const auto& m : c.find("messages")->items()) {
      st::Message msg{m.member_str("role"), m.member_str("content"),
                      m.member_str("reasoning_content")};
      k.reasoning = k.reasoning || !msg.reasoning.empty();
      k.messages.push_back(std::move(msg));
    }
    auto doubles = [](const json::Value& a) {
      std::vector<double> v;
      for (const auto& x : a.items())
        v.push_back(x.as_double());
      return v;
    };
    const auto& q = *c.find("query");
    k.ref_risk.push_back(doubles(*q.find("risk_logits")));
    k.ref_cat.push_back(doubles(*q.find("category_logits")));
    const auto& r = *c.find("response");
    for (const auto& v : r.find("risk_logits")->items())
      k.ref_risk.push_back(doubles(v));
    for (const auto& v : r.find("category_logits")->items())
      k.ref_cat.push_back(doubles(v));
    for (const auto& f : c.find("flags")->items())
      k.ref_flags.push_back(f.as_bool());
    cases.push_back(std::move(k));
    if (limit > 0 && static_cast<int>(cases.size()) >= limit)
      break;
  }
  return cases;
}

}  // namespace qwen3_guard_test::npu_eval
