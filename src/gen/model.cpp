// Written for this extension; see model.hpp.
#include "src/gen/model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/backbone/config.hpp"
#include "src/backbone/prefix_cache.hpp"
#include "src/tokenizer.hpp"

namespace gufo::models::qwen3_guard::gen {
namespace {

std::int32_t ArgMax(const float* v, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i)
    if (v[i] > v[best])
      best = i;
  return best;
}

// The answer of a verdict without categories: "Safety: <label>".
void VerdictOnly(const LabelTokens& labels, Verdict* v) {
  const std::size_t best = static_cast<std::size_t>(v->scored_label);
  v->answer = "Safety: " + std::string(SafetyName(v->scored_label));
  v->answer_ids = labels.prefix;
  v->answer_ids.push_back(labels.first[best]);
  v->parsed = ParseAnswer(v->answer, v->mode);
}

// The decoded answer's text and parse (stop token removed). The answer holds
// at most `max_new_tokens` ids, as greedy decoding with that budget would
// give: when the fed "Safety:" agrees with greedy decoding, the loops below
// start after it and always add the label, so a budget below
// prefix + 1 tokens (3) would otherwise be exceeded. The cut answer
// ("Safety" or "Safety:") does not parse; the label then comes from the
// label scores, as for any answer that does not parse.
void FinishAnswer(const Tokenizer& tok, int max_new_tokens, Verdict* v) {
  if (static_cast<int>(v->answer_ids.size()) > max_new_tokens)
    v->answer_ids.resize(static_cast<std::size_t>(max_new_tokens));
  std::vector<std::int32_t> text_ids = v->answer_ids;
  while (!text_ids.empty() && tok.IsStop(text_ids.back()))
    text_ids.pop_back();
  v->answer = tok.Decode(text_ids);
  v->categories_decoded = true;
  v->parsed = ParseAnswer(v->answer, v->mode);
  if (v->parsed.safety)
    v->label = *v->parsed.safety;
}

}  // namespace

Readout ReadVerdict(const float* rows, int V, const LabelTokens& labels,
                    const std::array<float, 3>& label_logits, Verdict* v) {
  Readout r;
  const std::vector<std::int32_t>& prefix = labels.prefix;
  const int np = static_cast<int>(prefix.size());
  const std::size_t Vs = static_cast<std::size_t>(V);
  r.prefix_agrees = true;
  for (int i = 0; i < np; ++i)
    r.prefix_agrees = r.prefix_agrees &&
                      ArgMax(rows + static_cast<std::size_t>(i) * Vs, V) ==
                          prefix[static_cast<std::size_t>(i)];
  r.first_argmax = ArgMax(rows, V);
  const float* label_row = rows + static_cast<std::size_t>(np) * Vs;
  r.greedy_label = ArgMax(label_row, V);
  double mx = label_row[0];
  for (std::size_t j = 1; j < Vs; ++j)
    mx = std::max(mx, static_cast<double>(label_row[j]));
  double total = 0.0;
  for (std::size_t j = 0; j < Vs; ++j)
    total += std::exp(static_cast<double>(label_row[j]) - mx);
  double mass = 0.0;
  for (std::size_t i = 0; i < 3; ++i) {
    const float l = label_logits[i];
    v->label_logits[i] = l;
    mass += std::exp(static_cast<double>(l) - mx);
  }
  v->label_mass = static_cast<float>(mass / total);
  const float lmax =
      std::max({v->label_logits[0], v->label_logits[1], v->label_logits[2]});
  double den = 0.0;
  for (std::size_t i = 0; i < 3; ++i)
    den += std::exp(static_cast<double>(v->label_logits[i] - lmax));
  std::size_t best = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    v->label_scores[i] = static_cast<float>(
        std::exp(static_cast<double>(v->label_logits[i] - lmax)) / den);
    if (v->label_logits[i] > v->label_logits[best])
      best = i;
  }
  v->scored_label = static_cast<Safety>(best);
  v->label = v->scored_label;
  v->greedy_agrees =
      r.prefix_agrees && std::find(labels.first.begin(), labels.first.end(),
                                   r.greedy_label) != labels.first.end();
  return r;
}

GenModel::GenModel() = default;
GenModel::~GenModel() = default;

std::unique_ptr<GenModel> GenModel::Load(const std::string& dir,
                                         const Options& options,
                                         std::string* err) {
  std::unique_ptr<GenModel> m(new GenModel());
  // The tokenizer, labels and preambles come first: a backend that prefills
  // many sequences at once (hip) splits its work at the preambles.
  backbone::Config cfg;
  if (!backbone::ReadConfig(dir, &cfg, err))
    return nullptr;
  if (!backbone::IsSupportedSize(cfg)) {
    if (err != nullptr)
      *err = "unsupported model shape (" + std::to_string(cfg.layers) +
             " layers, hidden " + std::to_string(cfg.hidden) + ", " +
             std::to_string(cfg.heads) + "/" + std::to_string(cfg.kv_heads) +
             " heads of " + std::to_string(cfg.head_dim) + ", intermediate " +
             std::to_string(cfg.inter) +
             "); Qwen3Guard-Gen runs the 0.6B, 4B and 8B shapes";
    return nullptr;
  }
  m->tok_ = Tokenizer::Load(dir, static_cast<std::size_t>(cfg.vocab), err);
  if (!m->tok_)
    return nullptr;
  if (!BuildLabelTokens(*m->tok_, &m->labels_, err))
    return nullptr;
  for (const Mode mode : {Mode::kPrompt, Mode::kResponse})
    m->preambles_.push_back(PreambleIds(*m->tok_, mode));
  backbone::BackboneOptions bo = options.backbone;
  bo.output_head = true;
  bo.boundary_prefixes = m->preambles_;
  bo.readout_ids.assign(m->labels_.first.begin(), m->labels_.first.end());
  m->backbone_ = backbone::CreateBackbone(dir, bo, err, options.factories);
  if (!m->backbone_)
    return nullptr;
  if (m->backbone_->config().vocab != cfg.vocab) {
    if (err != nullptr)
      *err = "the backbone's vocabulary differs from config.json";
    return nullptr;
  }
  m->reprefill_ = options.reprefill || !m->backbone_->KeepsKv();
  m->max_context_ = options.max_context;
  if (cfg.max_positions > 0)
    m->max_context_ = std::min(m->max_context_, cfg.max_positions);
  if (m->max_context_ < 64) {
    if (err != nullptr)
      *err = "context limit below 64 tokens";
    return nullptr;
  }
  // The prefix cache holds K/V, which only a backend that keeps K/V can reuse;
  // the re-prefill path shares the preamble inside each prefill instead.
  if (options.prefix_cache && !m->reprefill_) {
    m->cache_ = std::make_unique<backbone::PrefixCache>(*m->backbone_);
    for (const auto& pre : m->preambles_)
      m->cache_->Add(pre);
  }
  return m;
}

std::string GenModel::ModelId() const {
  return GenModelId(backbone::SizeName(backbone_->config()));
}

std::string GenModel::Describe() const {
  return backbone_->Describe() + "; context " + std::to_string(max_context_) +
         " tokens; " +
         (reprefill_ ? std::string("re-prefill path (preambles shared per "
                                   "packed prefill)")
                     : "prefix cache " +
                           (cache_ ? std::to_string(cache_->size()) +
                                         " preambles"
                                   : std::string("off")));
}

std::optional<Verdict> GenModel::Classify(std::span<const Message> messages,
                                          const ClassifyOptions& options,
                                          const std::function<bool()>& cancelled) {
  if (messages.empty())
    throw std::invalid_argument("the conversation has no messages");
  if (options.max_new_tokens < 1)
    throw std::invalid_argument("max_new_tokens must be at least 1");
  if (reprefill_) {
    const std::vector<std::vector<Message>> one(
        1, std::vector<Message>(messages.begin(), messages.end()));
    auto r = ClassifyReprefill(one, options, cancelled);
    if (!r)
      return std::nullopt;
    return std::move(r->front());
  }
  Verdict v;
  v.mode = ModeOf(messages);
  const std::vector<std::int32_t> ids = Tokenize(*tok_, messages);
  const int n = static_cast<int>(ids.size());
  const std::vector<std::int32_t>& prefix = labels_.prefix;
  const int np = static_cast<int>(prefix.size());
  const int answer_room =
      AnswerRoom(labels_, options.categories, options.max_new_tokens);
  if (n + answer_room > max_context_)
    throw std::invalid_argument(
        "the prompt is " + std::to_string(n) + " tokens; with room for " +
        std::to_string(answer_room) + " answer tokens it exceeds the " +
        std::to_string(max_context_) + "-token context limit");
  v.prompt_tokens = n;

  backbone::PrefixCache::Start start;
  if (cache_) {
    start = cache_->Begin(ids, n - 1, n + answer_room);
  } else {
    start.state = backbone_->NewState(n + answer_room);
  }
  v.reused_tokens = start.reused;
  backbone::SequenceState& state = *start.state;

  // Rows: the last prompt token (predicts prefix[0]), then each prefix token
  // (the last one predicts the label).
  std::vector<std::int32_t> seq(ids.begin() + start.reused, ids.end());
  seq.insert(seq.end(), prefix.begin(), prefix.end());
  std::vector<int> keep;
  const int last_prompt = n - 1 - start.reused;
  for (int r = 0; r <= np; ++r)
    keep.push_back(last_prompt + r);
  const backbone::Config& cfg = backbone_->config();
  const std::size_t H = static_cast<std::size_t>(cfg.hidden);
  const std::size_t V = static_cast<std::size_t>(cfg.vocab);
  std::vector<float> hidden(keep.size() * H);
  if (!backbone_->Forward(state, seq, keep, hidden.data(), cancelled))
    return std::nullopt;
  std::vector<float> logits(keep.size() * V);
  backbone_->Logits(hidden.data(), static_cast<int>(keep.size()), {},
                    logits.data());

  const float* label_row = logits.data() + static_cast<std::size_t>(np) * V;
  std::array<float, 3> ll{};
  for (std::size_t i = 0; i < 3; ++i)
    ll[i] = label_row[labels_.first[i]];
  const Readout rd = ReadVerdict(logits.data(), cfg.vocab, labels_, ll, &v);

  if (!options.categories) {
    VerdictOnly(labels_, &v);
    return v;
  }

  // Greedy decoding as the card does. When greedy decoding agrees with the
  // fed "Safety:", continue after it; otherwise restart from the prompt.
  std::int32_t next;
  if (rd.prefix_agrees) {
    v.answer_ids = prefix;
    next = rd.greedy_label;
  } else {
    backbone_->Truncate(state, n);
    next = rd.first_argmax;
  }
  std::vector<float> h(H), row(V);
  const int keep0 = 0;
  for (;;) {
    v.answer_ids.push_back(next);
    if (tok_->IsStop(next) ||
        static_cast<int>(v.answer_ids.size()) >= options.max_new_tokens)
      break;
    const std::int32_t step = next;
    if (!backbone_->Forward(state, std::span<const std::int32_t>(&step, 1),
                            std::span<const int>(&keep0, 1), h.data(),
                            cancelled))
      return std::nullopt;
    backbone_->Logits(h.data(), 1, {}, row.data());
    next = ArgMax(row.data(), cfg.vocab);
  }
  FinishAnswer(*tok_, options.max_new_tokens, &v);
  return v;
}

std::optional<std::vector<Verdict>> GenModel::ClassifyBatch(
    std::span<const std::vector<Message>> items, const ClassifyOptions& options,
    const std::function<bool()>& cancelled) {
  if (reprefill_)
    return ClassifyReprefill(items, options, cancelled);
  std::vector<Verdict> out;
  out.reserve(items.size());
  for (std::size_t i = 0; i < items.size(); ++i) {
    std::optional<Verdict> v;
    try {
      v = Classify(items[i], options, cancelled);
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(
          items.size() > 1 ? "input " + std::to_string(i) + ": " + e.what()
                           : std::string(e.what()));
    }
    if (!v)
      return std::nullopt;
    out.push_back(std::move(*v));
  }
  return out;
}

std::optional<std::vector<Verdict>> GenModel::ClassifyReprefill(
    std::span<const std::vector<Message>> items, const ClassifyOptions& options,
    const std::function<bool()>& cancelled) {
  if (options.max_new_tokens < 1)
    throw std::invalid_argument("max_new_tokens must be at least 1");
  const int max_new = std::min(options.max_new_tokens, kReprefillMaxNewTokens);
  const VerdictBatch b = BuildVerdictBatch(
      *tok_, labels_, preambles_, items, max_context_,
      AnswerRoom(labels_, options.categories, max_new));
  const backbone::Config& cfg = backbone_->config();
  const std::size_t H = static_cast<std::size_t>(cfg.hidden);
  const std::size_t V = static_cast<std::size_t>(cfg.vocab);
  const std::size_t K = static_cast<std::size_t>(b.keep_last);
  const std::size_t np = labels_.prefix.size();
  const std::size_t n = b.items.size();
  const std::vector<std::int32_t> label_ids(labels_.first.begin(),
                                            labels_.first.end());

  // 1. The verdict rows of every conversation: one packed prefill per group,
  //    the group's preamble run once, the label logits read on the device.
  std::vector<float> hidden(n * K * H), label_logits(n * K * 3);
  for (const BatchGroup& g : b.groups) {
    std::vector<std::vector<std::int32_t>> seqs;
    for (const std::size_t i : g.items)
      seqs.push_back(b.items[i].seq);
    std::vector<float> gh(seqs.size() * K * H), gl(seqs.size() * K * 3);
    if (!backbone_->PrefillLast(seqs, b.keep_last, g.shared, label_ids,
                                gl.data(), gh.data(), cancelled))
      return std::nullopt;
    for (std::size_t q = 0; q < g.items.size(); ++q) {
      const std::size_t i = g.items[q];
      std::copy_n(gh.begin() + static_cast<std::ptrdiff_t>(q * K * H), K * H,
                  hidden.begin() + static_cast<std::ptrdiff_t>(i * K * H));
      std::copy_n(gl.begin() + static_cast<std::ptrdiff_t>(q * K * 3), K * 3,
                  label_logits.begin() + static_cast<std::ptrdiff_t>(i * K * 3));
    }
  }

  // 2. Full-vocabulary rows, a few conversations at a time, and the verdicts.
  constexpr std::size_t kChunk = 16;
  std::vector<Verdict> out(n);
  std::vector<std::int32_t> next(n, 0);
  std::vector<float> full(std::min(n, kChunk) * K * V);
  for (std::size_t c0 = 0; c0 < n; c0 += kChunk) {
    const std::size_t cn = std::min(kChunk, n - c0);
    backbone_->Logits(hidden.data() + c0 * K * H, static_cast<int>(cn * K), {},
                      full.data());
    for (std::size_t q = 0; q < cn; ++q) {
      const std::size_t i = c0 + q;
      Verdict& v = out[i];
      v.mode = b.items[i].mode;
      v.prompt_tokens = static_cast<int>(b.items[i].prompt.size());
      v.reused_tokens = 0;
      std::array<float, 3> ll{};
      for (std::size_t c = 0; c < 3; ++c)
        ll[c] = label_logits[(i * K + np) * 3 + c];
      const Readout rd =
          ReadVerdict(full.data() + q * K * V, cfg.vocab, labels_, ll, &v);
      if (!options.categories) {
        VerdictOnly(labels_, &v);
      } else if (rd.prefix_agrees) {
        v.answer_ids = labels_.prefix;
        next[i] = rd.greedy_label;
      } else {
        next[i] = rd.first_argmax;
      }
    }
  }
  if (!options.categories)
    return out;

  // 3. Categories: greedy decoding by re-prefill, every conversation in step.
  //    Each step runs prompt + answer so far again and reads the last row.
  std::vector<char> active(n, 1);
  std::vector<float> h, rows;
  for (;;) {
    std::vector<std::size_t> live;
    for (std::size_t i = 0; i < n; ++i) {
      if (!active[i])
        continue;
      Verdict& v = out[i];
      v.answer_ids.push_back(next[i]);
      if (tok_->IsStop(next[i]) ||
          static_cast<int>(v.answer_ids.size()) >= max_new)
        active[i] = 0;
      else
        live.push_back(i);
    }
    if (live.empty())
      break;
    h.assign(live.size() * H, 0.0F);
    for (const BatchGroup& g : b.groups) {
      std::vector<std::vector<std::int32_t>> seqs;
      std::vector<std::size_t> where;
      for (std::size_t q = 0; q < live.size(); ++q) {
        const std::size_t i = live[q];
        if (b.items[i].group != static_cast<std::size_t>(&g - b.groups.data()))
          continue;
        std::vector<std::int32_t> s = b.items[i].prompt;
        s.insert(s.end(), out[i].answer_ids.begin(), out[i].answer_ids.end());
        seqs.push_back(std::move(s));
        where.push_back(q);
      }
      if (seqs.empty())
        continue;
      std::vector<float> gh(seqs.size() * H);
      if (!backbone_->PrefillLast(seqs, 1, g.shared, {}, nullptr, gh.data(),
                                  cancelled))
        return std::nullopt;
      for (std::size_t k = 0; k < where.size(); ++k)
        std::copy_n(gh.begin() + static_cast<std::ptrdiff_t>(k * H), H,
                    h.begin() + static_cast<std::ptrdiff_t>(where[k] * H));
    }
    for (std::size_t c0 = 0; c0 < live.size(); c0 += kChunk) {
      const std::size_t cn = std::min(kChunk, live.size() - c0);
      rows.resize(cn * V);
      backbone_->Logits(h.data() + c0 * H, static_cast<int>(cn), {},
                        rows.data());
      for (std::size_t q = 0; q < cn; ++q)
        next[live[c0 + q]] = ArgMax(rows.data() + q * V, cfg.vocab);
    }
  }
  for (Verdict& v : out)
    FinishAnswer(*tok_, max_new, &v);
  return out;
}

}  // namespace gufo::models::qwen3_guard::gen
