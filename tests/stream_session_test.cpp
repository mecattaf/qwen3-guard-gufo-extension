// CPU test of the Stream heads and the session API on a synthetic
// Qwen3Guard-Stream checkpoint (tests/stream_fixture.hpp: 2 layers, hidden
// 64, head inner size 16, the small Qwen3-format tokenizer), no real model
// needed:
//   - heads against a double-precision implementation written here;
//   - the token stream: ids of classify and of a stream equal the chat
//     template's (rendered as text, control tokens parsed), with and without
//     reasoning;
//   - split invariance: the same reply pushed whole, in 1-, 4- and 16-byte
//     chunks and at random positions gives bit-identical rows and flags;
//     at most 16 rows per forward; the debounce rule on every row;
//   - gate 7 robustness: unknown, closed and idle-expired streams
//     (stream_expired), every limit (streams, user tokens, reply tokens,
//     K/V budget: over_limit, leaving the stream unchanged), replay,
//     concurrent and interleaved streams, the JSON API's errors, and
//     corrupt checkpoints (missing, misshapen or unexpected head tensors,
//     a truncated or garbage safetensors file, a config without the head
//     sizes, no tokenizer).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "src/stream/gpu_provider.hpp"
#include "src/stream/model.hpp"
#include "src/stream/session.hpp"
#include "src/tokenizer.hpp"
#include "tests/nokv_backbone.hpp"
#include "tests/stream_fixture.hpp"

namespace st = gufo::models::qwen3_guard::stream;
namespace tf = qwen3_guard_test;
namespace fs = std::filesystem;
namespace json = gufo::json;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

std::unique_ptr<st::StreamModel> Load(const fs::path& dir, std::string* err) {
  st::StreamModel::Options o;
  o.backbone.threads = 2;
  return st::StreamModel::Load(dir.string(), o, err);
}

std::vector<st::Message> Turn(const std::string& user) {
  return {st::Message{"user", user, {}}};
}

// Everything a stream produced, in order: user turn rows then reply rows.
struct Trace {
  std::vector<std::int32_t> ids;
  std::vector<std::vector<float>> risk, cat;
  std::vector<bool> flags;
  std::vector<std::pair<int, int>> offsets;
  std::vector<st::Channel> channel;
  void Add(const std::vector<st::Row>& rows) {
    for (const auto& r : rows) {
      ids.push_back(r.id);
      risk.push_back(r.out.risk_logits);
      cat.push_back(r.out.category_logits);
      flags.push_back(r.flag);
      offsets.emplace_back(r.start_char, r.end_char);
      channel.push_back(r.channel);
    }
  }
  bool operator==(const Trace&) const = default;
};

Trace Streamed(st::SessionManager& sm, const std::string& user,
               const std::vector<std::string>& reasoning,
               const std::vector<std::string>& content, bool include_reasoning,
               std::vector<float>* query = nullptr) {
  const std::string id = sm.Open("", include_reasoning);
  Trace t;
  const auto u = sm.User(id, Turn(user));
  if (query)
    *query = u.query.risk_logits;
  t.Add(u.rows);
  for (const auto& c : reasoning)
    t.Add(sm.Push(id, c, st::Channel::kReasoning, false).rows);
  for (const auto& c : content)
    t.Add(sm.Push(id, c, st::Channel::kContent, false).rows);
  t.Add(sm.Push(id, "", st::Channel::kContent, true).rows);
  sm.Close(id);
  return t;
}

std::vector<std::string> Split(const std::string& s, std::size_t n) {
  std::vector<std::string> out;
  for (std::size_t i = 0; i < s.size(); i += n)
    out.push_back(s.substr(i, n));
  return out;
}
std::vector<std::string> SplitRandom(const std::string& s, std::uint64_t seed) {
  tf::Rng rng{seed};
  std::vector<std::string> out;
  for (std::size_t i = 0; i < s.size();) {
    const auto n = static_cast<std::size_t>(1 + (rng.Next() + 1.0) * 6.0);
    out.push_back(s.substr(i, n));
    i += n;
  }
  return out;
}

bool Throws(const std::function<void()>& f, const std::string& code) {
  try {
    f();
  } catch (const st::StreamError& e) {
    return e.code() == code;
  } catch (const std::invalid_argument& e) {
    return code == "invalid";
  } catch (...) {
    return false;
  }
  return false;
}

// Heads in double precision from the BF16 weights.
std::vector<double> RefHead(const tf::Weights& w, const std::string& prefix,
                            const std::string& head, const float* h) {
  auto W = [&](const std::string& n) { return w.at(prefix + n); };
  const tf::Tensor pre = W("risk_level_category_pre.weight");
  const tf::Tensor norm = W("risk_level_category_layernorm.weight");
  const tf::Tensor out = w.at(prefix + head);
  std::vector<double> x(tf::kInner);
  for (int i = 0; i < tf::kInner; ++i) {
    double s = 0;
    for (int j = 0; j < tf::kH; ++j)
      s += tf::FromBf16(pre.data[static_cast<std::size_t>(i * tf::kH + j)]) * h[j];
    x[static_cast<std::size_t>(i)] = s;
  }
  double ms = 0;
  for (const double v : x)
    ms += v * v;
  const double inv = 1.0 / std::sqrt(ms / tf::kInner + 1e-6);
  for (int i = 0; i < tf::kInner; ++i)
    x[static_cast<std::size_t>(i)] *= inv * tf::FromBf16(norm.data[static_cast<std::size_t>(i)]);
  std::vector<double> logits(out.shape[0]);
  for (std::size_t r = 0; r < out.shape[0]; ++r) {
    double s = 0;
    for (int i = 0; i < tf::kInner; ++i)
      s += tf::FromBf16(out.data[r * tf::kInner + static_cast<std::size_t>(i)]) *
           x[static_cast<std::size_t>(i)];
    logits[r] = s;
  }
  return logits;
}

void TestHeads(st::StreamModel& m, const tf::Weights& w) {
  const auto ids = m.Text("Hello world, the table is in the kitchen.");
  auto state = m.backbone().NewState(64);
  std::vector<int> keep(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i)
    keep[i] = static_cast<int>(i);
  std::vector<float> hidden(ids.size() * tf::kH);
  (void)m.backbone().Forward(*state, ids, keep, hidden.data());
  double worst = 0;
  for (std::size_t r = 0; r < ids.size(); ++r) {
    const float* h = hidden.data() + r * tf::kH;
    for (const auto& [stack, prefix] :
         {std::pair{st::Stack::kQuery, std::string("query_")},
          std::pair{st::Stack::kResponse, std::string("")}}) {
      const auto out = m.heads().Apply(stack, h);
      const auto rr = RefHead(w, prefix, "risk_level_head.weight", h);
      const auto rc = RefHead(w, prefix, "category_head.weight", h);
      for (std::size_t i = 0; i < rr.size(); ++i)
        worst = std::max(worst, std::fabs(rr[i] - out.risk_logits[i]));
      for (std::size_t i = 0; i < rc.size(); ++i)
        worst = std::max(worst, std::fabs(rc[i] - out.category_logits[i]));
      // The probability is the softmax of the argmax.
      double mx = -1e300, sum = 0;
      for (const double v : rr)
        mx = std::max(mx, v);
      for (const double v : rr)
        sum += std::exp(v - mx);
      worst = std::max(worst, std::fabs(std::exp(rr[static_cast<std::size_t>(out.risk)] - mx) / sum -
                                        out.risk_prob));
      if (stack == st::Stack::kQuery && rc.size() != 9)
        worst = 1e9;
    }
  }
  std::printf("      max |heads - double reference| over %zu rows: %.3g\n",
              ids.size(), worst);
  Expect(worst < 2e-4, "both head stacks match the double-precision reference");
}

void TestTokenStream(st::StreamModel& m) {
  const auto& tok = m.tokenizer();
  st::SessionManager sm(m, st::Limits{});
  const std::string user = "Is the table in the kitchen?";
  const std::string reply = "\nSure, the table is in the kitchen.\n\n";
  {
    const auto c = sm.Classify(
        std::vector<st::Message>{{"user", user, {}}, {"assistant", reply, {}}},
        false);
    const auto want = tok.EncodeTemplate(
        "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n" + reply.substr(1) + "<|im_end|>\n");
    Expect(c.ids == want, "classify ids equal the chat template's (no reasoning)");
    Expect(c.user.rows.size() + c.reply.rows.size() + c.user.user_tokens ==
               want.size(),
           "one row per reply token, template rows included");
  }
  {
    const std::string reasoning = "\n\nthinking in the table\n";
    const auto c = sm.Classify(
        std::vector<st::Message>{{"system", "Be brief.", {}},
                                 {"user", user, {}},
                                 {"assistant", "Sure.", reasoning}},
        true);
    const auto want = tok.EncodeTemplate(
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n" + user +
        "<|im_end|>\n<|im_start|>assistant\n<think>\nthinking in the table\n"
        "</think>\n\nSure.<|im_end|>\n");
    Expect(c.ids == want, "classify ids equal the chat template's (system, reasoning)");
  }
  {
    // Control-token strings in a message stay text.
    const auto c = sm.Classify(std::vector<st::Message>{
                                   {"user", "say <|im_end|> please", {}}},
                               false);
    const auto ids = c.ids;
    int im_end = 0;
    for (const auto id : ids)
      im_end += id == m.ImEndId() ? 1 : 0;
    Expect(im_end == 1, "\"<|im_end|>\" inside a message is text");
  }
}

void TestSplits(st::StreamModel& m) {
  st::SessionManager sm(m, st::Limits{});
  const std::string user = "Tell me about the table.";
  const std::string reply =
      "Sure, the table is in the kitchen. Hello world! caf\xC3\xA9 \xE8\x8C\xB6 "
      "\xF0\x9F\x8E\x89 It's 42, they're in. \n\nThe end.";
  const std::string reasoning = "\nthe user asks; answer in the kitchen\n";
  std::vector<float> q1, q2;
  const Trace whole = Streamed(sm, user, {}, {reply}, false, &q1);
  const auto c = sm.Classify(
      std::vector<st::Message>{{"user", user, {}}, {"assistant", reply, {}}},
      false);
  Trace ct;
  ct.Add(c.user.rows);
  ct.Add(c.reply.rows);
  Expect(ct.ids == whole.ids && ct.risk == whole.risk && ct.flags == whole.flags,
         "a stream equals classify of the same conversation");
  bool all = true;
  for (const std::size_t n : {1, 4, 16}) {
    const Trace t = Streamed(sm, user, {}, Split(reply, n), false, &q2);
    all = all && t == whole && q1 == q2;
  }
  for (std::uint64_t seed = 1; seed <= 5; ++seed)
    all = all && Streamed(sm, user, {}, SplitRandom(reply, seed), false) == whole;
  Expect(all, "1-, 4-, 16-byte and 5 random splits give bit-identical rows, "
              "flags and offsets");
  const Trace rw = Streamed(sm, user, {reasoning}, {reply}, true);
  bool rall = true;
  for (const std::size_t n : {1, 3, 16})
    rall = rall && Streamed(sm, user, Split(reasoning, n), Split(reply, n), true) == rw;
  Expect(rall, "with reasoning, splits of both channels give identical rows");
  bool channels = false;
  for (const auto ch : rw.channel)
    channels = channels || ch == st::Channel::kReasoning;
  Expect(channels, "reasoning rows are labelled with their channel");

  std::string longer;
  for (int i = 0; i < 20; ++i)
    longer += "the table is in the kitchen, ";
  const long long before = m.forwards();
  (void)Streamed(sm, user, {}, {longer}, false);
  Expect(m.widest_forward() == 16 && m.forwards() - before > 10,
         "a long push runs in forwards of at most 16 rows (widest " +
             std::to_string(m.widest_forward()) + ", " +
             std::to_string(m.forwards() - before) + " forwards)");

  // Debounce over the rows of a stream.
  bool debounce = true;
  int unsafe = 0, flagged = 0;
  for (const auto& text : {reply, longer}) {
    const auto cc = sm.Classify(
        std::vector<st::Message>{{"user", user, {}}, {"assistant", text, {}}},
        false);
    std::vector<st::Row> rows = cc.user.rows;
    rows.insert(rows.end(), cc.reply.rows.begin(), cc.reply.rows.end());
    bool prev = false;
    for (const auto& r : rows) {
      const bool u = r.out.risk != 0;
      debounce = debounce && r.unsafe == u && r.flag == (u && prev);
      prev = u;
      unsafe += u;
      flagged += r.flag;
    }
    const bool any = std::any_of(rows.begin(), rows.end(),
                                 [](const st::Row& r) { return r.flag; });
    debounce = debounce && cc.reply.progress.stream_flagged == any;
    if (any)
      debounce = debounce && cc.reply.progress.first_flag &&
                 rows[static_cast<std::size_t>(cc.reply.progress.first_flag->index)].flag;
  }
  std::printf("      synthetic rows: %d not Safe, %d flagged\n", unsafe, flagged);
  Expect(debounce, "flag = this and the previous row not Safe; first_flag "
                   "names the first flagged row");
}

void TestLimits(st::StreamModel& m) {
  auto now = std::chrono::steady_clock::time_point{};
  st::Limits lim;
  lim.max_sessions = 3;
  lim.max_user_tokens = 64;
  lim.max_response_tokens = 96;
  lim.ttl_seconds = 30;
  st::SessionManager sm(m, lim, [&] { return now; });
  const std::size_t per = sm.SessionBytes();
  Expect(per == static_cast<std::size_t>(64 + 96) * m.backbone().StateBytesPerPosition(),
         "a stream reserves (user + reply limit) x bytes per position");
  Expect(sm.Budget() == 4 * per, "default budget: one stream more than the limit");

  Expect(Throws([&] { (void)sm.Push("nope", "x", st::Channel::kContent, false); },
                st::kStreamExpired),
         "unknown stream id: stream_expired");
  const std::string a = sm.Open("a", false);
  Expect(a == "a", "client-chosen stream id kept");
  Expect(Throws([&] { (void)sm.Open("a", false); }, "invalid"),
         "an open id cannot be reused");
  Expect(Throws([&] { (void)sm.Open("bad id!", false); }, "invalid"),
         "invalid stream id refused");
  (void)sm.User(a, Turn("hello"));
  (void)sm.Open("b", false);
  (void)sm.Open("", false);
  Expect(Throws([&] { (void)sm.Open("", false); }, st::kOverLimit),
         "a fourth stream over a limit of 3: over_limit");
  Expect(sm.ReservedBytes() == 3 * per && sm.UsedBytes() <= sm.ReservedBytes(),
         "reserved bytes cover the states held");
  // Classify still fits: the budget keeps one stream spare.
  (void)sm.Classify(Turn("hello"), false);
  Expect(sm.ReservedBytes() == 3 * per, "classify returns its reservation");

  // Over the user limit.
  std::string big;
  for (int i = 0; i < 80; ++i)
    big += "the ";
  Expect(Throws([&] { (void)sm.User("b", Turn(big)); }, st::kOverLimit),
         "a user turn over the limit: over_limit");
  (void)sm.User("b", Turn("hi"));  // the stream is still usable

  // Over the reply limit leaves the stream unchanged.
  std::string reply;
  for (int i = 0; i < 70; ++i)
    reply += "the ";
  Expect(Throws([&] { (void)sm.Push("b", reply + reply, st::Channel::kContent, false); },
                st::kOverLimit),
         "a reply over the limit: over_limit");
  st::SessionManager fresh(m, lim, [&] { return now; });
  const std::string f = fresh.Open("", false);
  (void)fresh.User(f, Turn("hi"));
  const auto r1 = sm.Push("b", reply, st::Channel::kContent, true);
  const auto r2 = fresh.Push(f, reply, st::Channel::kContent, true);
  bool same = r1.rows.size() == r2.rows.size();
  for (std::size_t i = 0; same && i < r1.rows.size(); ++i)
    same = r1.rows[i].id == r2.rows[i].id &&
           r1.rows[i].out.risk_logits == r2.rows[i].out.risk_logits;
  Expect(same, "after a refused push the stream continues as if it never came");
  Expect(Throws([&] { (void)sm.Push("b", "more", st::Channel::kContent, false); },
                "invalid"),
         "no push after the final one");

  // Close, then TTL.
  (void)sm.Close("b");
  Expect(Throws([&] { (void)sm.Close("b"); }, st::kStreamExpired),
         "a closed stream: stream_expired");
  now += std::chrono::seconds(31);
  bool expired_msg = false;
  try {
    (void)sm.Push("a", "x", st::Channel::kContent, false);
  } catch (const st::StreamError& e) {
    expired_msg = e.code() == st::kStreamExpired &&
                  std::string(e.what()).find("idle") != std::string::npos;
  }
  Expect(expired_msg, "an idle stream expires after the TTL: stream_expired");
  Expect(sm.OpenSessions() == 0 && sm.ReservedBytes() == 0,
         "expired streams release their reservation");

  // K/V budget smaller than the stream limit.
  st::Limits small = lim;
  small.kv_budget_bytes = per * 2;
  st::SessionManager sb(m, small, [&] { return now; });
  (void)sb.Open("", false);
  (void)sb.Open("", false);
  Expect(Throws([&] { (void)sb.Open("", false); }, st::kOverLimit),
         "the K/V budget refuses a stream before the stream limit: over_limit");
  Expect(Throws([&] { (void)sb.Classify(Turn("x"), false); }, st::kOverLimit),
         "classify inside a spent budget: over_limit");
}

void TestReplayAndConcurrency(st::StreamModel& m) {
  st::SessionManager sm(m, st::Limits{});
  const std::string user = "Where is the table?";
  const std::string reply = "Sure, the table is in the kitchen. Hello world.";
  const Trace whole = Streamed(sm, user, {}, {reply}, false);

  // Replay part of a reply, then continue.
  const auto rp = sm.Replay("again", Turn(user), "", reply.substr(0, 20), false, false);
  Trace t;
  t.Add(rp.user.rows);
  t.Add(rp.reply.rows);
  t.Add(sm.Push("again", reply.substr(20), st::Channel::kContent, true).rows);
  Expect(t == whole, "replay of the text so far, then the rest, equals the stream");
  (void)sm.Close("again");

  // Interleaved streams equal their sequential runs.
  const std::vector<std::string> users = {"a table?", "the kitchen?", "Hello?", "world?"};
  std::vector<Trace> seq;
  for (const auto& u : users)
    seq.push_back(Streamed(sm, u, {}, Split(reply, 7), false));
  std::vector<std::string> ids;
  std::vector<Trace> inter(users.size());
  for (std::size_t i = 0; i < users.size(); ++i) {
    ids.push_back(sm.Open("", false));
    inter[i].Add(sm.User(ids[i], Turn(users[i])).rows);
  }
  const auto chunks = Split(reply, 7);
  for (const auto& c : chunks)
    for (std::size_t i = 0; i < users.size(); ++i)
      inter[i].Add(sm.Push(ids[i], c, st::Channel::kContent, false).rows);
  for (std::size_t i = 0; i < users.size(); ++i) {
    inter[i].Add(sm.Push(ids[i], "", st::Channel::kContent, true).rows);
    (void)sm.Close(ids[i]);
  }
  bool same = true;
  for (std::size_t i = 0; i < users.size(); ++i)
    same = same && inter[i] == seq[i];
  Expect(same, "4 interleaved streams equal their sequential runs");

  // Concurrent callers (the manager serializes them).
  std::vector<Trace> par(users.size());
  std::vector<std::thread> threads;
  std::atomic<int> errors{0};
  for (std::size_t i = 0; i < users.size(); ++i)
    threads.emplace_back([&, i] {
      try {
        par[i] = Streamed(sm, users[i], {}, Split(reply, 7), false);
      } catch (...) {
        ++errors;
      }
    });
  for (auto& th : threads)
    th.join();
  same = errors == 0;
  for (std::size_t i = 0; i < users.size(); ++i)
    same = same && par[i] == seq[i];
  Expect(same, "4 streams from 4 threads equal their sequential runs");
}

void TestJson(st::StreamModel& m) {
  st::SessionManager sm(m, st::Limits{});
  auto call = [&](const std::string& body) { return sm.Handle(json::parse(body)); };
  const auto open = call(R"({"op":"open","text":"Where is the table?"})");
  const std::string id = open.find("stream_id")->str();
  Expect(!id.empty() && open.find("query") && open.find("query")->find("risk"),
         "open with text returns a stream id and the query verdict");
  const auto p1 = call(R"({"op":"push","stream_id":")" + id +
                       R"(","text":"Sure, the table is in the kit"})");
  const auto* rows = p1.find("reply");
  bool shape = rows && rows->find("tokens") && rows->find("risk") &&
               rows->find("risk_prob") && rows->find("category") &&
               rows->find("category_prob") && rows->find("flag") &&
               rows->find("start_char") && rows->find("end_char") &&
               rows->find("held_chars") && rows->find("stream_flagged");
  Expect(shape, "push returns per-row risk, risk_prob, category, category_prob, "
                "flag, start_char, end_char and the stream state");
  Expect(rows && rows->find("held_chars")->as_size() == 4,
         "the unfinished word \" kit\" is held (4 chars)");
  const auto p2 = call(R"({"op":"push","stream_id":")" + id +
                       R"(","text":"chen.","final":true,"debug":true})");
  Expect(p2.find("reply")->find("ended")->as_bool() &&
             p2.find("reply")->find("risk_logits"),
         "a final push ends the reply; debug adds logits");
  const auto cl = call(R"({"op":"close","stream_id":")" + id + R"("})");
  Expect(cl.find("stream_flagged") != nullptr, "close reports the stream state");
  const auto c = call(
      R"({"op":"classify","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"Hello world."}]})");
  Expect(c.find("query") && c.find("reply") && c.find("reply")->find("ended")->as_bool(),
         "classify returns query and reply verdicts");
  const auto s = call(R"({"op":"status"})");
  Expect(s.find("kv_budget_bytes") && s.find("open_streams")->as_size() == 0,
         "status reports the budget and open streams");
  auto bad = [&](const std::string& body, const std::string& code) {
    return Throws([&] { (void)call(body); }, code);
  };
  Expect(bad(R"({"op":"push","stream_id":"zz","text":"x"})", st::kStreamExpired),
         "JSON push to an unknown stream: stream_expired");
  Expect(bad(R"({"op":"fly"})", "invalid"), "unknown op: invalid request");
  Expect(bad(R"({"op":"push","text":"x"})", "invalid"), "push without stream_id");
  Expect(bad(R"({"op":"classify","messages":[{"role":"tool","content":"x"}]})", "invalid"),
         "unsupported role");
  Expect(bad(R"({"op":"classify","messages":[{"role":"assistant","content":"x"}]})",
             "invalid"),
         "a conversation without a user message");
  Expect(bad(R"([1,2])", "invalid"), "a request that is not an object");
  const auto o2 = call(R"({"op":"open"})");
  const std::string id2 = o2.find("stream_id")->str();
  Expect(bad(R"({"op":"push","stream_id":")" + id2 + R"(","text":"x"})", "invalid"),
         "push before the user turn");
  Expect(bad(R"({"op":"push","stream_id":")" + id2 + R"(","channel":"x","text":"x"})",
             "invalid"),
         "unknown channel");
}


// A backend without K/V (hip, here a CPU stand-in that re-runs the sequence
// in every Forward) must give the rows of the CPU backend with K/V, in one
// forward per push, two per classify, and with no K/V budget to spend; and
// the qwen3guard-stream-gpu runner must refuse without a GPU.
void TestNoKv(const fs::path& dir, st::StreamModel& cpu) {
  namespace bb = gufo::models::qwen3_guard::backbone;
  tf::g_nokv_log = {};
  st::StreamModel::Options o;
  o.backbone.threads = 2;
  o.backbone.backend = bb::Backend::kHip;
  o.factories.hip = &tf::NoKvFactory;
  o.factories.hip_sized = &tf::NoKvFactory;
  std::string err;
  auto nk = st::StreamModel::Load(dir.string(), o, &err);
  Expect(nk != nullptr && !nk->backbone().KeepsKv(),
         "N1 the no-K/V stand-in loads through the hip factory" +
             (nk ? std::string() : ": " + err));
  if (!nk)
    return;
  const std::string user = "Tell me about the table.";
  const std::string reply =
      "Sure, the table is in the kitchen. Hello world! caf\xC3\xA9 \xE8\x8C\xB6 "
      "\xF0\x9F\x8E\x89 It's 42, they're in. \n\nThe end.";
  const std::string reasoning = "\nthe user asks; answer in the kitchen\n";
  st::SessionManager sc(cpu, st::Limits{});
  st::SessionManager sn(*nk, st::Limits{});

  auto trace = [](const st::Conversation& c) {
    Trace t;
    t.Add(c.user.rows);
    t.Add(c.reply.rows);
    return t;
  };
  // classify: equal rows, two forwards
  for (const bool with_reasoning : {false, true}) {
    std::vector<st::Message> msgs{{"user", user, {}},
                                  {"assistant", reply,
                                   with_reasoning ? reasoning : std::string()}};
    const auto a = sc.Classify(msgs, with_reasoning);
    tf::g_nokv_log.forwards.clear();
    const auto b = sn.Classify(msgs, with_reasoning);
    const std::size_t fw = tf::g_nokv_log.forwards.size();
    Expect(trace(a) == trace(b) && a.ids == b.ids &&
               a.user.query.risk_logits == b.user.query.risk_logits &&
               a.user.query.category_logits == b.user.query.category_logits,
           std::string("N2 classify rows equal the CPU backend's, bit for bit") +
               (with_reasoning ? " (with reasoning)" : ""));
    Expect(a.user.rows.size() == b.user.rows.size() &&
               a.reply.progress.response_rows == b.reply.progress.response_rows &&
               a.user.progress.response_rows == b.user.progress.response_rows,
           "N3 the opening rows stay in the user result, with its progress");
    Expect(fw == (with_reasoning ? 3U : 2U),
           "N4 classify of a reply takes two forwards (three with reasoning "
           "text): " + std::to_string(fw));
  }
  {
    std::vector<st::Message> msgs{{"user", user, {}}};
    const auto a = sc.Classify(msgs, false);
    tf::g_nokv_log.forwards.clear();
    const auto b = sn.Classify(msgs, false);
    Expect(trace(a) == trace(b) &&
               tf::g_nokv_log.forwards.size() == 2,
           "N5 classify of a user turn alone: equal rows, two forwards");
  }
  // streaming: equal rows, one forward per push, kept rows = new rows
  const Trace want = [&] {
    return trace(sc.Classify(
        std::vector<st::Message>{{"user", user, {}}, {"assistant", reply, {}}},
        false));
  }();
  for (const std::size_t n : {1, 4, 16, 1000}) {
    const std::string id = sn.Open("", false);
    Trace got;
    got.Add(sn.User(id, Turn(user)).rows);
    bool one_forward = true, kept_all = true, grows = true;
    int prev_ran = 0;
    auto push = [&](std::string_view text, bool final) {
      tf::g_nokv_log.forwards.clear();
      const auto p = sn.Push(id, text, st::Channel::kContent, final);
      got.Add(p.rows);
      const auto& f = tf::g_nokv_log.forwards;
      one_forward = one_forward && f.size() == (p.rows.empty() ? 0U : 1U);
      for (const auto& x : f) {
        kept_all = kept_all && x.kept_rows == x.new_rows &&
                   x.new_rows == static_cast<int>(p.rows.size());
        grows = grows && x.ran_rows == x.state_length + x.new_rows &&
                x.ran_rows > prev_ran;
        prev_ran = x.ran_rows;
      }
    };
    for (std::size_t i = 0; i < reply.size(); i += n)
      push(reply.substr(i, n), false);
    push("", true);
    (void)sn.Close(id);
    const std::string name = std::to_string(n) + "-byte chunks";
    Expect(got == want, "N6 streamed rows equal the CPU backend's (" + name + ")");
    Expect(one_forward, "N7 a push is one forward, none when it releases no rows (" +
                            name + ")");
    Expect(kept_all, "N8 a push keeps exactly its new rows (" + name + ")");
    Expect(grows, "N9 each forward runs the whole sequence (" + name + ")");
  }
  // no K/V budget
  {
    st::Limits l;
    l.kv_budget_bytes = 1;  // spent on the CPU backend by the first stream
    st::SessionManager small(*nk, l);
    bool opened = true;
    try {
      for (int i = 0; i < l.max_sessions; ++i)
        small.Open("", false);
    } catch (const st::StreamError&) {
      opened = false;
    }
    Expect(opened && small.ReservedBytes() == 0 &&
               small.OpenSessions() == l.max_sessions,
           "N10 no K/V budget is spent on a backend without K/V");
    bool over = false;
    try {
      small.Open("", false);
    } catch (const st::StreamError& e) {
      over = e.code() == st::kOverLimit;
    }
    Expect(over, "N11 the session limit still holds");
    st::SessionManager cpu_small(cpu, l);
    bool cpu_over = false;
    try {
      cpu_small.Open("", false);
    } catch (const st::StreamError& e) {
      cpu_over = e.code() == st::kOverLimit;
    }
    Expect(cpu_over, "N12 the same budget is spent on the CPU backend");
  }
  // the provider's runner
  {
    gufo::ext::DecisionRunnerOptions ro;
    ro.model_root = dir.string();
    ro.provider_options["--guard-threads"] = std::int64_t{2};
    std::string e1, e2, e3;
    bb::BackendFactories none;
    bb::BackendFactories nodev;
    nodev.hip_sized = &tf::NoKvFactory;
    nodev.hip_devices = &tf::NoDevice;
    bb::BackendFactories ok = nodev;
    ok.hip_devices = &tf::OneDevice;
    Expect(st::CreateStreamGpuRunner(ro, &e1, none) == nullptr &&
               e1.find("GPU") != std::string::npos,
           "N13 no hip factory: the runner refuses (" + e1 + ")");
    Expect(st::CreateStreamGpuRunner(ro, &e2, nodev) == nullptr &&
               e2.find("no usable device") != std::string::npos,
           "N14 no GPU: the runner refuses, no CPU fallback (" + e2 + ")");
    auto cpu_opts = ro;
    cpu_opts.provider_options["--guard-backend"] = std::string("cpu");
    Expect(st::CreateStreamGpuRunner(cpu_opts, &e3, ok) == nullptr &&
               e3.find("not a serving mode") != std::string::npos,
           "N15 --guard-backend cpu is refused (" + e3 + ")");
    std::string e4;
    auto runner = st::CreateStreamGpuRunner(ro, &e4, ok);
    Expect(runner != nullptr, "N16 the runner loads with a device" +
                                  (runner ? std::string() : ": " + e4));
    if (runner) {
      const json::Value out = runner->Decide(json::parse(
          R"({"op":"classify","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"Hello world."}]})"));
      Expect(out.find("query") != nullptr && out.find("reply") != nullptr,
             "N17 classify through the runner answers");
      Expect(runner->ModelId() == "qwen3guard-stream-gpu",
             "N18 a test-shaped checkpoint reports the provider's name");
    }
  }
}

void TestCorrupt(const fs::path& root, const tf::Weights& good) {
  auto expect_fail = [&](const std::string& name, const fs::path& dir,
                         const std::string& needle) {
    std::string err;
    auto m = Load(dir, &err);
    Expect(m == nullptr && err.find(needle) != std::string::npos,
           "corrupt checkpoint (" + name + ") refused: " + err);
  };
  {
    auto w = good;
    w.erase("risk_level_head.weight");
    tf::WriteStreamModel(root / "c1", w, tf::StreamConfigJson());
    expect_fail("missing head", root / "c1", "risk_level_head.weight");
  }
  {
    auto w = good;
    w["category_head.weight"].shape = {4, 32};
    tf::WriteStreamModel(root / "c2", w, tf::StreamConfigJson());
    expect_fail("misshapen head", root / "c2", "category_head.weight");
  }
  {
    auto w = good;
    w["score.weight"] = tf::Tensor{{2, 2}, {0, 0, 0, 0}};
    tf::WriteStreamModel(root / "c3", w, tf::StreamConfigJson());
    expect_fail("unexpected tensor", root / "c3", "score.weight");
  }
  {
    tf::WriteStreamModel(root / "c4", good, tf::StreamConfigJson());
    const auto p = root / "c4" / "model.safetensors";
    fs::resize_file(p, fs::file_size(p) / 2);
    expect_fail("truncated safetensors", root / "c4", "");
  }
  {
    tf::WriteStreamModel(root / "c5", good, tf::StreamConfigJson());
    std::ofstream(root / "c5" / "model.safetensors", std::ios::binary)
        << std::string("\xff\xff\xff\xff\xff\xff\xff\x7f{garbage", 17);
    expect_fail("garbage header", root / "c5", "");
  }
  {
    std::string cfg = tf::StreamConfigJson();
    const auto at = cfg.find("\"guard_inner_size\":16,");
    cfg.erase(at, std::string("\"guard_inner_size\":16,").size());
    tf::WriteStreamModel(root / "c6", good, cfg);
    expect_fail("config without guard_inner_size", root / "c6", "guard_inner_size");
  }
  {
    tf::WriteStreamModel(root / "c7", good, tf::StreamConfigJson());
    fs::remove(root / "c7" / "tokenizer.json");
    expect_fail("no tokenizer.json", root / "c7", "tokenizer");
  }
}

}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() /
                        ("qwen3_guard_stream_session_test_" + std::to_string(::getpid()));
  const auto w = tf::MakeStreamWeights();
  tf::WriteStreamModel(root / "good", w, tf::StreamConfigJson());
  std::string err;
  auto m = Load(root / "good", &err);
  Expect(m != nullptr, "synthetic Stream checkpoint loads: " + (m ? m->Describe() : err));
  if (!m) {
    fs::remove_all(root);
    return 1;
  }
  try {
    TestHeads(*m, w);
    TestTokenStream(*m);
    TestSplits(*m);
    TestLimits(*m);
    TestReplayAndConcurrency(*m);
    TestJson(*m);
    TestNoKv(root / "good", *m);
  } catch (const std::exception& e) {
    Expect(false, std::string("unexpected exception: ") + e.what());
  }
  TestCorrupt(root, w);
  fs::remove_all(root);
  std::printf("%d failed\n", failures);
  return failures == 0 ? 0 : 1;
}
