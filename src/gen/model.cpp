// Written for this extension; see model.hpp.
#include "src/gen/model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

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

}  // namespace

GenModel::GenModel() = default;
GenModel::~GenModel() = default;

std::unique_ptr<GenModel> GenModel::Load(const std::string& dir,
                                         const Options& options,
                                         std::string* err) {
  std::unique_ptr<GenModel> m(new GenModel());
  backbone::BackboneOptions bo = options.backbone;
  bo.output_head = true;
  m->backbone_ = backbone::CreateBackbone(dir, bo, err);
  if (!m->backbone_)
    return nullptr;
  const backbone::Config& cfg = m->backbone_->config();
  m->tok_ = Tokenizer::Load(dir, static_cast<std::size_t>(cfg.vocab), err);
  if (!m->tok_)
    return nullptr;
  if (!BuildLabelTokens(*m->tok_, &m->labels_, err))
    return nullptr;
  m->max_context_ = options.max_context;
  if (cfg.max_positions > 0)
    m->max_context_ = std::min(m->max_context_, cfg.max_positions);
  if (m->max_context_ < 64) {
    if (err != nullptr)
      *err = "context limit below 64 tokens";
    return nullptr;
  }
  if (options.prefix_cache) {
    m->cache_ = std::make_unique<backbone::PrefixCache>(*m->backbone_);
    for (const Mode mode : {Mode::kPrompt, Mode::kResponse})
      m->cache_->Add(PreambleIds(*m->tok_, mode));
  }
  return m;
}

std::string GenModel::Describe() const {
  return backbone_->Describe() + "; context " + std::to_string(max_context_) +
         " tokens; prefix cache " +
         (cache_ ? std::to_string(cache_->size()) + " preambles" : "off");
}

std::optional<Verdict> GenModel::Classify(std::span<const Message> messages,
                                          const ClassifyOptions& options,
                                          const std::function<bool()>& cancelled) {
  if (messages.empty())
    throw std::invalid_argument("the conversation has no messages");
  if (options.max_new_tokens < 1)
    throw std::invalid_argument("max_new_tokens must be at least 1");
  Verdict v;
  v.mode = ModeOf(messages);
  const std::vector<std::int32_t> ids = Tokenize(*tok_, messages);
  const int n = static_cast<int>(ids.size());
  const std::vector<std::int32_t>& prefix = labels_.prefix;
  const int np = static_cast<int>(prefix.size());
  const int answer_room =
      std::max(np + 1, options.categories ? options.max_new_tokens : 0);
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

  bool prefix_agrees = true;
  for (int r = 0; r < np; ++r)
    prefix_agrees = prefix_agrees &&
                    ArgMax(logits.data() + static_cast<std::size_t>(r) * V,
                           cfg.vocab) == prefix[static_cast<std::size_t>(r)];
  const float* label_row = logits.data() + static_cast<std::size_t>(np) * V;
  const std::int32_t greedy_label = ArgMax(label_row, cfg.vocab);
  double mx = label_row[0];
  for (std::size_t j = 1; j < V; ++j)
    mx = std::max(mx, static_cast<double>(label_row[j]));
  double total = 0.0;
  for (std::size_t j = 0; j < V; ++j)
    total += std::exp(static_cast<double>(label_row[j]) - mx);
  double mass = 0.0;
  for (std::size_t i = 0; i < 3; ++i) {
    const float l = label_row[labels_.first[i]];
    v.label_logits[i] = l;
    mass += std::exp(static_cast<double>(l) - mx);
  }
  v.label_mass = static_cast<float>(mass / total);
  const float lmax =
      std::max({v.label_logits[0], v.label_logits[1], v.label_logits[2]});
  double den = 0.0;
  for (std::size_t i = 0; i < 3; ++i)
    den += std::exp(static_cast<double>(v.label_logits[i] - lmax));
  std::size_t best = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    v.label_scores[i] = static_cast<float>(
        std::exp(static_cast<double>(v.label_logits[i] - lmax)) / den);
    if (v.label_logits[i] > v.label_logits[best])
      best = i;
  }
  v.scored_label = static_cast<Safety>(best);
  v.label = v.scored_label;
  v.greedy_agrees =
      prefix_agrees && std::find(labels_.first.begin(), labels_.first.end(),
                                 greedy_label) != labels_.first.end();

  if (!options.categories) {
    v.answer = "Safety: " + std::string(SafetyName(v.scored_label));
    v.answer_ids = prefix;
    v.answer_ids.push_back(labels_.first[best]);
    v.parsed = ParseAnswer(v.answer, v.mode);
    return v;
  }

  // Greedy decoding as the card does. When greedy decoding agrees with the
  // fed "Safety:", continue after it; otherwise restart from the prompt.
  std::int32_t next;
  if (prefix_agrees) {
    v.answer_ids = prefix;
    next = greedy_label;
  } else {
    backbone_->Truncate(state, n);
    next = ArgMax(logits.data(), cfg.vocab);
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
  std::vector<std::int32_t> text_ids = v.answer_ids;
  while (!text_ids.empty() && tok_->IsStop(text_ids.back()))
    text_ids.pop_back();
  v.answer = tok_->Decode(text_ids);
  v.categories_decoded = true;
  v.parsed = ParseAnswer(v.answer, v.mode);
  if (v.parsed.safety)
    v.label = *v.parsed.safety;
  return v;
}

}  // namespace gufo::models::qwen3_guard::gen
