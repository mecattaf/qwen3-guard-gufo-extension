// GPU test of Qwen3Guard-Stream-4B and -8B on the sized hip backend
// (Backend::kHip, gfx1151; the qwen3guard-stream-gpu provider's path). GPU
// lane only: written and compiled, not run before the GPU lane opens
// (docs/HARDWARE.md). Skips with 77 without the model
// (GUFO_QWEN3_GUARD_SIZED_STREAM_MODEL), the fixture, or a gfx1151 device.
//
//   qwen3_guard_hipx_stream_test [--reference FILE] [--out FILE] [--limit N]
//
//   S1 gate 3 (the sized parity test's checks and thresholds, unchanged) on
//      the 20 conversations of tests/fixtures/sizes/stream-<size>/
//      reference.json, through the same SessionManager the provider uses
//      (4 sessions, 1024 + 1024 positions, one forward per push because the
//      backend keeps no K/V). Splits: 16-byte chunks for all, and 1-byte,
//      4-byte, per-character and random for every fifth conversation.
//   S2 latency of a push of 64 tokens (the reply's rows, response stack, all
//      rows kept) after 256 and after 1024 tokens of context, median of 5,
//      from a clone of the same context state: the cost of re-running the
//      sequence in every push.
//   S3 latency of one 1024-token user turn (query stack, last row kept).
// Every number goes to --out. Test code only: it reads an environment
// variable.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/hipx/hipx_backbone.hpp"
#include "src/backbone/hip/hip_backbone.hpp"
#include "src/stream/model.hpp"
#include "src/stream/session.hpp"

namespace st = gufo::models::qwen3_guard::stream;
namespace json = gufo::json;

namespace {

std::vector<double> Softmax(const std::vector<double>& l) {
  const double mx = *std::max_element(l.begin(), l.end());
  double sum = 0;
  for (const double v : l)
    sum += std::exp(v - mx);
  std::vector<double> p;
  for (const double v : l)
    p.push_back(std::exp(v - mx) / sum);
  return p;
}

std::vector<double> Doubles(const json::Value& a) {
  std::vector<double> out;
  for (const auto& v : a.items())
    out.push_back(v.as_double());
  return out;
}

int ArgMax(const std::vector<double>& v) {
  return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

struct Stats {
  long long rows = 0, risk_agree = 0, cat_agree = 0;
  double prob_diff = 0, logit_diff = 0;
  void Compare(const std::vector<float>& got_r, const std::vector<float>& got_c,
               const std::vector<double>& ref_r, const std::vector<double>& ref_c) {
    ++rows;
    std::vector<double> gr(got_r.begin(), got_r.end()), gc(got_c.begin(), got_c.end());
    risk_agree += ArgMax(gr) == ArgMax(ref_r);
    cat_agree += ArgMax(gc) == ArgMax(ref_c);
    for (const auto& [g, r] : {std::pair{&gr, &ref_r}, std::pair{&gc, &ref_c}}) {
      const auto pg = Softmax(*g), pr = Softmax(*r);
      for (std::size_t i = 0; i < pg.size(); ++i) {
        prob_diff = std::max(prob_diff, std::fabs(pg[i] - pr[i]));
        logit_diff = std::max(logit_diff, std::fabs((*g)[i] - (*r)[i]));
      }
    }
  }
  [[nodiscard]] double RiskRate() const { return rows ? double(risk_agree) / rows : 1; }
  [[nodiscard]] double CatRate() const { return rows ? double(cat_agree) / rows : 1; }
  [[nodiscard]] json::Value Json() const {
    json::Value o = json::Value::object();
    o["rows"] = rows;
    o["risk_agree"] = risk_agree;
    o["category_agree"] = cat_agree;
    o["risk_agreement"] = RiskRate();
    o["category_agreement"] = CatRate();
    o["prob_max_abs_diff"] = prob_diff;
    o["logit_max_abs_diff"] = logit_diff;
    return o;
  }
};

std::vector<st::Row> AllRows(const st::Conversation& c) {
  std::vector<st::Row> rows = c.user.rows;
  rows.insert(rows.end(), c.reply.rows.begin(), c.reply.rows.end());
  return rows;
}

std::vector<std::string> SplitBytes(const std::string& s, std::size_t n) {
  std::vector<std::string> out;
  for (std::size_t i = 0; i < s.size(); i += n)
    out.push_back(s.substr(i, n));
  return out;
}
std::vector<std::string> SplitChars(const std::string& s) {
  std::vector<std::string> out;
  for (std::size_t i = 0; i < s.size();) {
    std::size_t e = i + 1;
    while (e < s.size() && (static_cast<unsigned char>(s[e]) & 0xC0) == 0x80)
      ++e;
    out.push_back(s.substr(i, e - i));
    i = e;
  }
  return out;
}
std::vector<std::string> SplitRandom(const std::string& s, std::uint64_t seed) {
  std::vector<std::string> out;
  for (std::size_t i = 0; i < s.size();) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::size_t n = 1 + (seed >> 33) % 9;
    out.push_back(s.substr(i, n));
    i += n;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_path, ref_path;
  int threads = 16;
  long long limit = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc)
      out_path = argv[++i];
    else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
      threads = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--limit") == 0 && i + 1 < argc)
      limit = std::atoll(argv[++i]);
    else if (std::strcmp(argv[i], "--reference") == 0 && i + 1 < argc)
      ref_path = argv[++i];
  }
  const char* dir = std::getenv("GUFO_QWEN3_GUARD_SIZED_STREAM_MODEL");
  if (dir == nullptr || *dir == '\0') {
    std::printf("SKIP  GUFO_QWEN3_GUARD_SIZED_STREAM_MODEL is not set\n");
    return 77;
  }
  namespace hp = gufo::models::qwen3_guard::backbone::hip;
  namespace hx = gufo::models::qwen3_guard::backbone::hipx;
  if (hp::UsableDeviceCount() < 1) {
    std::printf("SKIP  no usable gfx1151 device\n");
    return 77;
  }
  st::StreamModel::Options mo;
  mo.backbone.threads = threads;
  mo.backbone.backend = gufo::models::qwen3_guard::backbone::Backend::kHip;
  mo.factories.hip = &hp::CreateHipBackbone;
  mo.factories.hip_sized = &hx::CreateSizedHipBackbone;
  mo.factories.hip_devices = &hp::UsableDeviceCount;
  std::string err;
  const auto t_load = std::chrono::steady_clock::now();
  auto model = st::StreamModel::Load(dir, mo, &err);
  if (!model) {
    std::printf("FAIL  load: %s\n", err.c_str());
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
  std::printf("      %s (%.1fs)\n", model->Describe().c_str(), load_s);
  const std::string size =
      gufo::models::qwen3_guard::backbone::SizeName(model->backbone().config());
  if (size != "4b" && size != "8b") {
    std::printf("FAIL  not a 4B or 8B Stream checkpoint (size \"%s\")\n", size.c_str());
    return 1;
  }
  if (ref_path.empty())
    ref_path = std::string(QWEN3_GUARD_FIXTURES) + "/sizes/stream-" + size + "/reference.json";
  std::ifstream rf(ref_path);
  if (!rf) {
    std::printf("SKIP  %s is missing\n", ref_path.c_str());
    return 77;
  }
  std::stringstream ss;
  ss << rf.rdbuf();
  const json::Value ref = json::parse(ss.str());
  // The provider's defaults.
  st::Limits limits;
  limits.max_sessions = 4;
  limits.max_user_tokens = 1024;
  limits.max_response_tokens = 1024;
  st::SessionManager sm(*model, limits);

  // The label maps must be the reference's.
  bool labels = true;
  const auto& hc = model->heads_config();
  const auto* lm = ref.find("label_maps");
  auto same_map = [&](const char* key, const std::vector<std::string>& got) {
    const auto* m = lm ? lm->find(key) : nullptr;
    if (m == nullptr || m->members().size() != got.size())
      return false;
    for (std::size_t i = 0; i < got.size(); ++i)
      if (m->member_str(std::to_string(i)) != got[i])
        return false;
    return true;
  };
  labels = same_map("response_risk", hc.response_risk) &&
           same_map("response_category", hc.response_category) &&
           same_map("query_risk", hc.query_risk) &&
           same_map("query_category", hc.query_category);

  Stats query, reply;
  int ids_equal = 0, debounce_equal = 0, first_flag_equal = 0, cases = 0;
  double invariance = 0;
  int invariance_runs = 0, invariance_ids_equal = 0, invariance_flags_equal = 0;
  json::Value per_case = json::Value::array();
  std::vector<std::string> misses;
  const auto t0 = std::chrono::steady_clock::now();
  for (const auto& c : ref.find("cases")->items()) {
    if (limit > 0 && cases >= limit)
      break;
    ++cases;
    const std::string id = c.member_str("id");
    std::vector<st::Message> messages;
    bool reasoning = false;
    for (const auto& m : c.find("messages")->items()) {
      st::Message msg{m.member_str("role"), m.member_str("content"),
                      m.member_str("reasoning_content")};
      reasoning = reasoning || !msg.reasoning.empty();
      messages.push_back(std::move(msg));
    }
    std::vector<std::int32_t> want_ids;
    for (const auto& v : c.find("ids")->items())
      want_ids.push_back(static_cast<std::int32_t>(v.as_double()));

    const st::Conversation got = sm.Classify(messages, reasoning);
    const bool ids_ok = got.ids == want_ids;
    ids_equal += ids_ok;
    if (!ids_ok)
      misses.push_back(id + ": token ids differ");

    // Query verdict.
    const auto& q = *c.find("query");
    query.Compare(got.user.query.risk_logits, got.user.query.category_logits,
                  Doubles(*q.find("risk_logits")), Doubles(*q.find("category_logits")));

    // Reply rows.
    const auto rows = AllRows(got);
    const auto& r = *c.find("response");
    const auto& rl = r.find("risk_logits")->items();
    const auto& cl = r.find("category_logits")->items();
    const auto& rflags = c.find("flags")->items();
    bool rows_ok = rows.size() == rl.size();
    if (!rows_ok)
      misses.push_back(id + ": " + std::to_string(rows.size()) + " rows, reference " +
                       std::to_string(rl.size()));
    bool flags_ok = rows_ok && rflags.size() == rows.size();
    Stats one;
    for (std::size_t i = 0; rows_ok && i < rows.size(); ++i) {
      reply.Compare(rows[i].out.risk_logits, rows[i].out.category_logits,
                    Doubles(rl[i]), Doubles(cl[i]));
      one.Compare(rows[i].out.risk_logits, rows[i].out.category_logits,
                  Doubles(rl[i]), Doubles(cl[i]));
      flags_ok = flags_ok && rows[i].flag == rflags[i].as_bool();
    }
    debounce_equal += flags_ok;
    const auto* rff = c.find("first_flag");
    const int ref_first = rff == nullptr || rff->is_null() ? -1 : static_cast<int>(rff->as_double());
    const auto& prog = got.reply.progress;
    const int our_first = prog.first_flag ? prog.first_flag->index : -1;
    first_flag_equal += ref_first == our_first;
    if (!flags_ok)
      misses.push_back(id + ": debounce flags differ");

    // Streamed as text: chunk invariance against classify.
    const st::Message& last = messages.back();
    if (last.role == "assistant") {
      std::vector<st::Message> turn(messages.begin(), messages.end() - 1);
      std::vector<std::pair<std::string, std::vector<std::string>>> splits = {
          {"16-byte", SplitBytes(last.content, 16)}};
      if ((cases - 1) % 5 == 0) {
        splits.push_back({"1-byte", SplitBytes(last.content, 1)});
        splits.push_back({"4-byte", SplitBytes(last.content, 4)});
        splits.push_back({"per-char", SplitChars(last.content)});
        splits.push_back({"random", SplitRandom(last.content, 1000 + cases)});
      }
      for (const auto& [name, chunks] : splits) {
        const std::string sid = sm.Open("", reasoning);
        std::vector<st::Row> srows = sm.User(sid, turn).rows;
        if (reasoning) {
          const auto rchunks = name == "16-byte" ? SplitBytes(last.reasoning, 16)
                               : name == "1-byte" ? SplitBytes(last.reasoning, 1)
                               : name == "4-byte" ? SplitBytes(last.reasoning, 4)
                               : name == "per-char" ? SplitChars(last.reasoning)
                                                    : SplitRandom(last.reasoning, 7 + cases);
          for (const auto& ch : rchunks) {
            const auto p = sm.Push(sid, ch, st::Channel::kReasoning, false);
            srows.insert(srows.end(), p.rows.begin(), p.rows.end());
          }
        }
        for (const auto& ch : chunks) {
          const auto p = sm.Push(sid, ch, st::Channel::kContent, false);
          srows.insert(srows.end(), p.rows.begin(), p.rows.end());
        }
        const auto p = sm.Push(sid, "", st::Channel::kContent, true);
        srows.insert(srows.end(), p.rows.begin(), p.rows.end());
        (void)sm.Close(sid);
        ++invariance_runs;
        bool ids_same = srows.size() == rows.size();
        bool flags_same = ids_same;
        for (std::size_t i = 0; ids_same && i < rows.size(); ++i) {
          ids_same = srows[i].id == rows[i].id;
          flags_same = flags_same && srows[i].flag == rows[i].flag;
          for (std::size_t k = 0; k < rows[i].out.risk_logits.size(); ++k)
            invariance = std::max(invariance,
                                  double(std::fabs(srows[i].out.risk_logits[k] -
                                                   rows[i].out.risk_logits[k])));
          for (std::size_t k = 0; k < rows[i].out.category_logits.size(); ++k)
            invariance = std::max(invariance,
                                  double(std::fabs(srows[i].out.category_logits[k] -
                                                   rows[i].out.category_logits[k])));
          invariance = std::max(invariance, double(std::fabs(srows[i].out.risk_prob -
                                                             rows[i].out.risk_prob)));
        }
        invariance_ids_equal += ids_same;
        invariance_flags_equal += flags_same;
        if (!ids_same || !flags_same)
          misses.push_back(id + ": " + name + " split differs from classify");
      }
    }
    json::Value pc = json::Value::object();
    pc["id"] = id;
    pc["ids_equal"] = ids_ok;
    pc["rows"] = static_cast<long long>(rows.size());
    pc["flags_equal"] = flags_ok;
    pc["first_flag"] = our_first;
    pc["reference_first_flag"] = ref_first;
    pc["risk_agree"] = one.risk_agree;
    pc["category_agree"] = one.cat_agree;
    pc["prob_max_abs_diff"] = one.prob_diff;
    per_case.push_back(std::move(pc));
    std::printf("      %-26s ids %s rows %3zu risk %lld/%lld cat %lld/%lld dp %.2e flags %s\n",
                id.c_str(), ids_ok ? "=" : "DIFF", rows.size(), one.risk_agree, one.rows,
                one.cat_agree, one.rows, one.prob_diff, flags_ok ? "=" : "DIFF");
  }
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();


  // S2, S3: latency. A context of N tokens is a state holding N ids (the
  // backend keeps no K/V); each timed push runs on a clone of it.
  json::Value lat = json::Value::object();
  {
    namespace sb = gufo::models::qwen3_guard::backbone;
    std::vector<std::int32_t> unit = model->Text("The table is in the kitchen, next to the window. ");
    auto make = [&](std::size_t n) {
      std::vector<std::int32_t> ids;
      while (ids.size() < n)
        ids.insert(ids.end(), unit.begin(), unit.end());
      ids.resize(n);
      return ids;
    };
    auto median = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    sb::Backbone& bb = model->backbone();
    for (const std::size_t ctx : {256U, 1024U}) {
      auto base = bb.NewState(static_cast<int>(ctx + 64));
      (void)model->Run(*base, make(ctx), st::Stack::kQuery, false, 0);
      const auto push = make(64);
      std::vector<double> t;
      for (int rep = 0; rep < 5; ++rep) {
        auto s = bb.Clone(*base, -1, static_cast<int>(ctx + 64));
        const auto a = now();
        (void)model->Run(*s, push, st::Stack::kResponse, true, 0);
        t.push_back(ms(a, now()));
      }
      const double m = median(t);
      std::printf("      S2 64-token push after %zu tokens of context: %.1f ms (median of 5)\n",
                  ctx, m);
      lat["push64_ctx" + std::to_string(ctx) + "_ms"] = m;
    }
    {
      const auto turn = make(1024);
      std::vector<double> t;
      for (int rep = 0; rep < 3; ++rep) {
        auto s = bb.NewState(1024);
        const auto a = now();
        (void)model->Run(*s, turn, st::Stack::kQuery, false, 0);
        t.push_back(ms(a, now()));
      }
      const double m = median(t);
      std::printf("      S3 one 1024-token user turn: %.1f ms (median of 3)\n", m);
      lat["user_turn_1024_ms"] = m;
    }
  }

  Stats all = reply;
  all.rows += query.rows;
  all.risk_agree += query.risk_agree;
  all.cat_agree += query.cat_agree;
  all.prob_diff = std::max(all.prob_diff, query.prob_diff);
  all.logit_diff = std::max(all.logit_diff, query.logit_diff);

  struct Gate {
    const char* name;
    double value, limit;
    bool at_least;
  };
  const std::vector<Gate> gates = {
      {"risk argmax agreement", all.RiskRate(), 0.999, true},
      {"category argmax agreement", all.CatRate(), 0.995, true},
      {"probability max abs diff", all.prob_diff, 2e-3, false},
      {"chunk invariance (max abs diff)", invariance, 1e-4, false},
      {"streams with identical debounce flags", double(debounce_equal) / cases, 1.0, true},
      {"conversations with the reference's token ids", double(ids_equal) / cases, 1.0, true},
      {"split runs with classify's ids and flags",
       invariance_runs ? double(std::min(invariance_ids_equal, invariance_flags_equal)) /
                             invariance_runs
                       : 1.0,
       1.0, true},
  };
  int failed = labels ? 0 : 1;
  std::printf("%s  label maps equal the reference's\n", labels ? "PASS" : "FAIL");
  json::Value gj = json::Value::array();
  for (const auto& g : gates) {
    const bool ok = g.at_least ? g.value >= g.limit : g.value <= g.limit;
    failed += !ok;
    std::printf("%s  %s: %.6g (%s %.3g)\n", ok ? "PASS" : "FAIL", g.name, g.value,
                g.at_least ? ">=" : "<=", g.limit);
    json::Value o = json::Value::object();
    o["gate"] = g.name;
    o["value"] = g.value;
    o["limit"] = g.limit;
    o["pass"] = ok;
    gj.push_back(std::move(o));
  }
  std::printf("      %d conversations, %lld reply rows, %d split runs, first flags equal "
              "%d/%d, %.1fs\n",
              cases, reply.rows, invariance_runs, first_flag_equal, cases, secs);
  for (const auto& m : misses)
    std::printf("      miss: %s\n", m.c_str());
  if (!out_path.empty()) {
    json::Value rep = json::Value::object();
    rep["schema"] = "qwen3_guard.hipx-stream.v1";
    rep["model"] = model->Describe();
    rep["threads"] = threads;
    rep["size"] = size;
    rep["reference"] = ref_path;
    rep["conversations"] = cases;
    rep["query"] = query.Json();
    rep["reply"] = reply.Json();
    rep["all"] = all.Json();
    rep["ids_equal"] = ids_equal;
    rep["debounce_equal"] = debounce_equal;
    rep["first_flag_equal"] = first_flag_equal;
    rep["chunk_invariance_max_abs_diff"] = invariance;
    rep["split_runs"] = invariance_runs;
    rep["split_runs_ids_equal"] = invariance_ids_equal;
    rep["split_runs_flags_equal"] = invariance_flags_equal;
    rep["seconds"] = secs;
    rep["load_seconds"] = load_s;
    rep["latency"] = std::move(lat);
    rep["gates"] = std::move(gj);
    rep["cases"] = std::move(per_case);
    json::Value mj = json::Value::array();
    for (const auto& m : misses)
      mj.push_back(m);
    rep["misses"] = std::move(mj);
    std::ofstream(out_path) << rep.dump() << "\n";
  }
  return failed == 0 ? 0 : 1;
}
