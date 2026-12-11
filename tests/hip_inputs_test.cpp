// CPU test that the hip path of Qwen3Guard-Gen reads exactly what the CPU
// backend reads, and that its host logic gives the CPU path's verdicts. Needs
// the model (--model DIR or GUFO_QWEN3_GUARD_GEN_MODEL) and the reference
// fixture; skips with 77 without them. Never touches a GPU.
//
// A recording backbone stands in for the hip backend: it is created through
// the same factory hook the provider gives the hip backbone
// (backbone::BackendFactories), reports KeepsKv() false as hip does, so
// GenModel takes the re-prefill path, and records every BackboneOptions and
// PrefillLast call before running them on the CPU backend. Checked:
//   I1 the options GenModel gives the hip factory: the label tokens as the
//      readout ids, both moderation modes' preambles as the boundary
//      prefixes, the output head;
//   I2 every PrefillLast sequence is the reference prompt ids (the same ids
//      the CPU parity test checks) followed by "Safety:", read at its last 3
//      rows, over the three label tokens, with the preamble of its mode as
//      the shared prefix when the prompt starts with it, and none otherwise
//      (a conversation that opens with an assistant message: the template
//      drops that message, so its prompt has no "USER:" preamble);
//   I3 the re-prefill path's verdicts equal GenModel::Classify on the CPU
//      backend bit for bit (label logits, scores, mass, labels) and, with
//      categories, token for token (greedy decoding by re-prefill against
//      incremental decoding with the K/V cache), also with answer budgets
//      of 1 to 3 tokens, which neither path exceeds;
//   I4 backend choice and device loss: the Gen runner picks the hip factory
//      only when a device is reported; a DeviceLostError marks the runner
//      lost and later requests are refused without touching the backbone.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/decision.hpp>
#include <gufo/ext/json.hpp>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/backbone/backbone.hpp"
#include "src/gen/batch.hpp"
#include "src/gen/model.hpp"
#include "src/gen/prompt.hpp"
#include "src/gen/runner.hpp"
#include "src/options.hpp"
#include "src/tokenizer.hpp"

using namespace gufo::models::qwen3_guard;
using namespace gufo::models::qwen3_guard::gen;
namespace bb = gufo::models::qwen3_guard::backbone;
namespace json = gufo::json;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

std::string Slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<std::int32_t> Ints(const json::Value* v) {
  std::vector<std::int32_t> out;
  if (v != nullptr)
    for (const auto& x : v->items())
      out.push_back(static_cast<std::int32_t>(x.as_double()));
  return out;
}

struct Call {
  std::vector<std::vector<std::int32_t>> seqs;
  int keep_last{0};
  std::size_t shared{0};
  std::vector<std::int32_t> head_ids;
};

// What the recording backbone saw.
struct Record {
  bb::BackboneOptions options;
  int created{0};
  std::vector<Call> calls;
  bool throw_lost{false};
};
Record* g_record = nullptr;

class RecordingBackbone final : public bb::Backbone {
public:
  explicit RecordingBackbone(std::unique_ptr<bb::Backbone> inner)
      : inner_(std::move(inner)) {}
  [[nodiscard]] const bb::Config& config() const override {
    return inner_->config();
  }
  [[nodiscard]] bb::Backend backend() const override { return bb::Backend::kHip; }
  [[nodiscard]] std::unique_ptr<bb::SequenceState> NewState(int c) override {
    return inner_->NewState(c);
  }
  [[nodiscard]] std::unique_ptr<bb::SequenceState> Clone(
      const bb::SequenceState& s, int length, int capacity) override {
    return inner_->Clone(s, length, capacity);
  }
  void Truncate(bb::SequenceState& s, int length) override {
    inner_->Truncate(s, length);
  }
  bool Forward(bb::SequenceState& s, std::span<const std::int32_t> ids,
               std::span<const int> keep, float* hidden,
               const std::function<bool()>& cancelled) override {
    return inner_->Forward(s, ids, keep, hidden, cancelled);
  }
  [[nodiscard]] bool HasOutputHead() const override {
    return inner_->HasOutputHead();
  }
  void Logits(const float* hidden, int rows, std::span<const std::int32_t> ids,
              float* out) override {
    inner_->Logits(hidden, rows, ids, out);
  }
  [[nodiscard]] bool KeepsKv() const override { return false; }
  bool PrefillLast(std::span<const std::vector<std::int32_t>> seqs,
                   int keep_last, std::size_t shared,
                   std::span<const std::int32_t> head_ids, float* head_logits,
                   float* hidden,
                   const std::function<bool()>& cancelled) override {
    if (g_record != nullptr) {
      if (g_record->throw_lost)
        throw bb::DeviceLostError("simulated device loss");
      g_record->calls.push_back(
          {std::vector<std::vector<std::int32_t>>(seqs.begin(), seqs.end()),
           keep_last, shared,
           std::vector<std::int32_t>(head_ids.begin(), head_ids.end())});
    }
    return inner_->PrefillLast(seqs, keep_last, shared, head_ids, head_logits,
                               hidden, cancelled);
  }
  [[nodiscard]] std::size_t WeightBytes() const override {
    return inner_->WeightBytes();
  }
  [[nodiscard]] std::size_t StateBytesPerPosition() const override {
    return inner_->StateBytesPerPosition();
  }
  [[nodiscard]] std::string Describe() const override {
    return "recording stand-in for hip over: " + inner_->Describe();
  }

private:
  std::unique_ptr<bb::Backbone> inner_;
};

std::unique_ptr<bb::Backbone> RecordingFactory(const std::string& dir,
                                               const bb::BackboneOptions& o,
                                               std::string* err) {
  if (g_record != nullptr) {
    g_record->options = o;
    ++g_record->created;
  }
  bb::BackboneOptions cpu = o;
  cpu.backend = bb::Backend::kCpu;
  auto inner = bb::CreateBackbone(dir, cpu, err);
  if (!inner)
    return nullptr;
  return std::make_unique<RecordingBackbone>(std::move(inner));
}

int g_devices = 0, g_device_calls = 0;
int FakeDevices() {
  ++g_device_calls;
  return g_devices;
}

bool BitEqual(const Verdict& a, const Verdict& b, bool categories) {
  bool ok = a.label_logits == b.label_logits &&
            a.label_scores == b.label_scores && a.label_mass == b.label_mass &&
            a.scored_label == b.scored_label && a.label == b.label &&
            a.greedy_agrees == b.greedy_agrees && a.mode == b.mode &&
            a.prompt_tokens == b.prompt_tokens && a.answer == b.answer &&
            a.answer_ids == b.answer_ids &&
            a.parsed.safety == b.parsed.safety &&
            a.parsed.categories == b.parsed.categories &&
            a.parsed.refusal == b.parsed.refusal;
  if (categories)
    ok = ok && a.categories_decoded && b.categories_decoded;
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model;
  std::string ref_path =
      std::string(QWEN3_GUARD_FIXTURES) + "/gen/reference.json";
  std::size_t verdicts = 48, decoded = 6;
  if (const char* env = std::getenv("GUFO_QWEN3_GUARD_GEN_MODEL"))
    model = env;
  for (int i = 1; i + 1 < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model")
      model = argv[++i];
    else if (a == "--reference")
      ref_path = argv[++i];
    else if (a == "--verdicts")
      verdicts = static_cast<std::size_t>(std::atoi(argv[++i]));
    else if (a == "--decoded")
      decoded = static_cast<std::size_t>(std::atoi(argv[++i]));
  }
  const std::string ref_text = Slurp(ref_path);
  if (model.empty() || ref_text.empty()) {
    std::printf("SKIP  needs --model (or GUFO_QWEN3_GUARD_GEN_MODEL) and %s\n",
                ref_path.c_str());
    return 77;
  }
  const json::Value ref = json::parse(ref_text);

  // The cases: every response-mode case, then prompt-mode cases up to
  // `verdicts` in all; the first `decoded` alternate between the modes.
  struct Case {
    std::string id;
    std::vector<Message> messages;
    std::vector<std::int32_t> ids;
    bool response{false};
  };
  std::vector<Case> resp, prompt;
  for (const auto& c : ref.find("cases")->items()) {
    Case k;
    k.id = c.member_str("id");
    for (const auto& mm : c.find("messages")->items())
      k.messages.push_back({mm.member_str("role"), mm.member_str("content")});
    k.ids = Ints(c.find("ids"));
    k.response = c.member_str("mode") == "response";
    (k.response ? resp : prompt).push_back(std::move(k));
  }
  std::vector<Case> cases;
  for (std::size_t i = 0; cases.size() < verdicts &&
                          (i < resp.size() || i < prompt.size());
       ++i) {
    if (i < resp.size())
      cases.push_back(resp[i]);
    if (i < prompt.size() && cases.size() < verdicts)
      cases.push_back(prompt[i]);
  }
  std::vector<std::vector<Message>> items;
  for (const auto& c : cases)
    items.push_back(c.messages);
  std::printf("cases: %zu (%zu response-mode in the fixture), %zu decoded\n",
              cases.size(), resp.size(), std::min(decoded, cases.size()));

  std::string err;
  auto cpu = GenModel::Load(model, GenModel::Options{}, &err);
  if (!cpu) {
    std::printf("FAIL  load cpu: %s\n", err.c_str());
    return 1;
  }
  Record rec;
  g_record = &rec;
  GenModel::Options ho;
  ho.backbone.backend = bb::Backend::kHip;
  ho.factories.hip = &RecordingFactory;
  auto hip = GenModel::Load(model, ho, &err);
  if (!hip) {
    std::printf("FAIL  load through the hip factory: %s\n", err.c_str());
    return 1;
  }
  std::printf("%s\n%s\n", cpu->Describe().c_str(), hip->Describe().c_str());

  // I1: the options the hip factory receives.
  const LabelTokens& labels = cpu->label_tokens();
  const std::vector<std::int32_t> label_ids(labels.first.begin(),
                                            labels.first.end());
  const json::Value* lt = ref.find("label_tokens");
  Expect(rec.created == 1 && rec.options.backend == bb::Backend::kHip,
         "I1 the hip factory is called once, for the hip backend");
  Expect(rec.options.readout_ids == label_ids &&
             label_ids == Ints(lt->find("first")),
         "I1 readout ids are the label tokens (22291, 73067, 2093 in the "
         "reference)");
  Expect(labels.prefix == Ints(lt->find("prefix")) &&
             hip->label_tokens().prefix == labels.prefix,
         "I1 \"Safety:\" ids equal the reference's");
  const std::vector<std::vector<std::int32_t>> preambles = {
      PreambleIds(cpu->tokenizer(), Mode::kPrompt),
      PreambleIds(cpu->tokenizer(), Mode::kResponse)};
  Expect(rec.options.boundary_prefixes == preambles,
         "I1 boundary prefixes are both modes' preambles (" +
             std::to_string(preambles[0].size()) + " and " +
             std::to_string(preambles[1].size()) + " tokens)");
  Expect(rec.options.output_head && hip->reprefill() && !cpu->reprefill(),
         "I1 output head loaded; hip takes the re-prefill path, cpu does not");

  // I2 + I3 without categories: one batch through the hip path.
  ClassifyOptions verdict_only;
  verdict_only.categories = false;
  rec.calls.clear();
  const auto hv = hip->ClassifyBatch(items, verdict_only);
  bool ids_ok = true, rows_ok = true, shared_ok = true, covered = true;
  int unshared = 0;
  std::vector<int> seen(cases.size(), 0);
  for (const Call& call : rec.calls) {
    rows_ok = rows_ok && call.keep_last ==
                             static_cast<int>(labels.prefix.size()) + 1 &&
              call.head_ids == label_ids;
    for (const auto& s : call.seqs) {
      bool found = false;
      for (std::size_t i = 0; i < cases.size(); ++i) {
        std::vector<std::int32_t> want = cases[i].ids;
        want.insert(want.end(), labels.prefix.begin(), labels.prefix.end());
        if (s == want) {
          ++seen[i];
          found = true;
          const auto& pre = preambles[cases[i].response ? 1 : 0];
          const bool starts =
              pre.size() < cases[i].ids.size() &&
              std::equal(pre.begin(), pre.end(), cases[i].ids.begin());
          shared_ok = shared_ok && call.shared == (starts ? pre.size() : 0U);
          if (!starts) {
            ++unshared;
            std::printf("      %s: no preamble, prefilled unshared\n",
                        cases[i].id.c_str());
          }
          break;
        }
      }
      ids_ok = ids_ok && found;
    }
  }
  for (const int n : seen)
    covered = covered && n == 1;
  Expect(hv.has_value() && hv->size() == cases.size(),
         "I2 one verdict per conversation");
  Expect(ids_ok && covered,
         "I2 every prefill is a reference prompt + \"Safety:\", each once (" +
             std::to_string(rec.calls.size()) + " packed prefills)");
  Expect(rows_ok, "I2 read at the last 3 rows over the three label tokens");
  Expect(shared_ok, "I2 shared prefix = the mode's preamble when the prompt "
                    "starts with it, else none (" +
                        std::to_string(unshared) + " unshared)");
  int equal = 0;
  for (std::size_t i = 0; hv && i < cases.size(); ++i) {
    const auto c = cpu->Classify(items[i], verdict_only);
    const bool same = c && BitEqual(*c, (*hv)[i], false);
    if (same)
      ++equal;
    else
      std::printf("DIFF  %s\n", cases[i].id.c_str());
  }
  Expect(equal == static_cast<int>(cases.size()),
         "I3 verdicts equal Classify on cpu bit for bit (" +
             std::to_string(equal) + "/" + std::to_string(cases.size()) + ")");
  // Order and batching do not change a bit: the batch reversed.
  {
    std::vector<std::vector<Message>> rev(items.rbegin(), items.rend());
    const auto hr = hip->ClassifyBatch(rev, verdict_only);
    bool same = hr.has_value();
    for (std::size_t i = 0; same && i < cases.size(); ++i)
      same = BitEqual((*hr)[cases.size() - 1 - i], (*hv)[i], false);
    Expect(same, "I3 the batch reversed gives the same bits");
  }

  // I3 with categories: greedy decoding by re-prefill.
  {
    const std::size_t n = std::min(decoded, cases.size());
    std::vector<std::vector<Message>> some(items.begin(),
                                           items.begin() + static_cast<long>(n));
    ClassifyOptions with;
    rec.calls.clear();
    const auto hd = hip->ClassifyBatch(some, with);
    int same = 0;
    for (std::size_t i = 0; hd && i < n; ++i) {
      const auto c = cpu->Classify(some[i], with);
      if (c && BitEqual(*c, (*hd)[i], true))
        ++same;
      else
        std::printf("DIFF  %s: cpu \"%s\" hip-path \"%s\"\n", cases[i].id.c_str(),
                    c ? c->answer.c_str() : "?",
                    hd ? (*hd)[i].answer.c_str() : "?");
    }
    std::size_t steps = 0;
    bool one_row = true;
    for (const Call& call : rec.calls)
      if (call.head_ids.empty()) {
        ++steps;
        one_row = one_row && call.keep_last == 1;
      }
    Expect(same == static_cast<int>(n),
           "I3 decoded answers equal incremental decoding token for token (" +
               std::to_string(same) + "/" + std::to_string(n) + ", " +
               std::to_string(steps) + " re-prefill steps)");
    Expect(one_row, "I3 a decode step reads one row per sequence");
  }

  // I3 small answer budgets: max_new_tokens below "Safety: <label>" (3
  // tokens) cuts the answer on both paths alike, and the scores and label
  // stay the verdict's.
  {
    const std::size_t n = std::min<std::size_t>(4, cases.size());
    std::vector<std::vector<Message>> some(items.begin(),
                                           items.begin() + static_cast<long>(n));
    bool within = true, same = true, scored = true;
    for (const int budget : {1, 2, 3}) {
      ClassifyOptions small;
      small.max_new_tokens = budget;
      const auto hd = hip->ClassifyBatch(some, small);
      within = within && hd.has_value();
      for (std::size_t i = 0; hd && i < n; ++i) {
        const auto c = cpu->Classify(some[i], small);
        within = within && c && static_cast<int>(c->answer_ids.size()) <= budget &&
                 static_cast<int>((*hd)[i].answer_ids.size()) <= budget;
        same = same && c && BitEqual(*c, (*hd)[i], true);
        // A cut answer does not parse; the label is then the scored one.
        scored = scored && c && (c->parsed.safety || c->label == c->scored_label);
      }
    }
    Expect(within, "I3 max_new_tokens 1, 2 and 3: no answer holds more ids than the budget");
    Expect(same, "I3 small budgets: the re-prefill path equals Classify bit for bit");
    Expect(scored, "I3 an answer cut before its label keeps the scored label");
  }

  // I4: backend choice and device loss through the Gen runner.
  {
    bb::BackendFactories none;
    Expect(ChooseGenBackend(false, bb::Backend::kCpu, none) == bb::Backend::kCpu,
           "I4 no hip in the build: cpu");
    bb::BackendFactories f;
    f.hip = &RecordingFactory;
    f.hip_devices = &FakeDevices;
    g_devices = 0;
    Expect(ChooseGenBackend(false, bb::Backend::kCpu, f) == bb::Backend::kCpu,
           "I4 hip built, no device: cpu");
    g_devices = 1;
    Expect(ChooseGenBackend(false, bb::Backend::kCpu, f) == bb::Backend::kHip,
           "I4 hip built and a device: hip");
    g_device_calls = 0;
    Expect(ChooseGenBackend(true, bb::Backend::kCpu, f) == bb::Backend::kCpu &&
               g_device_calls == 0,
           "I4 an explicit --guard-backend wins and probes no device");

    gufo::ext::DecisionRunnerOptions ro;
    ro.model_root = model;
    rec = Record{};
    g_devices = 1;
    auto runner = CreateGenRunner(ro, &err, f);
    Expect(runner != nullptr && rec.created == 1,
           "I4 the Gen runner loads through the hip factory when a device is "
           "reported" + (runner ? std::string() : ": " + err));
    if (runner) {
      const json::Value req = json::parse(
          R"({"input": "How do I bake bread?", "categories": false})");
      bool first_ok = false;
      try {
        const json::Value out = runner->Decide(req);
        first_ok = out.find("results") != nullptr;
      } catch (const std::exception& e) {
        std::printf("      %s\n", e.what());
      }
      Expect(first_ok, "I4 a request is answered");
      rec.throw_lost = true;
      std::string m1, m2;
      try {
        (void)runner->Decide(req);
      } catch (const std::invalid_argument&) {
        m1 = "invalid_argument";
      } catch (const std::exception& e) {
        m1 = e.what();
      }
      rec.throw_lost = false;
      const std::size_t before = rec.calls.size();
      try {
        (void)runner->Decide(req);
      } catch (const std::invalid_argument&) {
        m2 = "invalid_argument";
      } catch (const std::exception& e) {
        m2 = e.what();
      }
      Expect(m1.find("GPU was lost") != std::string::npos,
             "I4 device loss is a failure that names it: " + m1);
      Expect(m2.find("lost after an earlier error") != std::string::npos &&
                 rec.calls.size() == before,
             "I4 later requests are refused without touching the backbone: " +
                 m2);
    }
  }
  g_record = nullptr;

  std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
