// Written for this extension; see model.hpp.
#include "src/stream/model.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "src/tokenizer.hpp"

namespace gufo::models::qwen3_guard::stream {

StreamModel::StreamModel() = default;
StreamModel::~StreamModel() = default;

std::unique_ptr<StreamModel> StreamModel::Load(const std::string& dir,
                                               const Options& options,
                                               std::string* err) {
  std::ifstream f(dir + "/config.json", std::ios::binary);
  if (!f) {
    if (err != nullptr)
      *err = "cannot read " + dir + "/config.json";
    return nullptr;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  HeadsConfig hc;
  if (!ParseHeadsConfig(ss.str(), &hc, err))
    return nullptr;
  std::unique_ptr<StreamModel> m(new StreamModel());
  backbone::BackboneOptions bo = options.backbone;
  bo.output_head = false;  // the Stream checkpoint has no lm_head
  m->backbone_ = backbone::CreateBackbone(dir, bo, err, options.factories);
  if (!m->backbone_)
    return nullptr;
  const backbone::Config& cfg = m->backbone_->config();
  m->heads_ = Heads::Load(dir, cfg.hidden, cfg.eps, hc,
                          err);
  if (!m->heads_)
    return nullptr;
  m->tok_ = Tokenizer::Load(dir, static_cast<std::size_t>(cfg.vocab), err);
  if (!m->tok_)
    return nullptr;
  const auto im_start = m->tok_->Control("<|im_start|>");
  const auto im_end = m->tok_->Control("<|im_end|>");
  const auto think = m->tok_->Control("<think>");
  const auto think_end = m->tok_->Control("</think>");
  if (!im_start || !im_end || !think || !think_end) {
    if (err != nullptr)
      *err = "tokenizer.json lacks <|im_start|>, <|im_end|>, <think> or </think>";
    return nullptr;
  }
  m->im_start_ = *im_start;
  m->im_end_ = *im_end;
  m->think_end_ = *think_end;
  m->reply_open_ = m->Text("\n");
  m->reply_open_.push_back(*im_start);
  for (const std::int32_t id : m->Text("assistant\n"))
    m->reply_open_.push_back(id);
  m->reply_open_.push_back(*think);
  return m;
}

const HeadsConfig& StreamModel::heads_config() const {
  return heads_->config();
}

std::vector<std::int32_t> StreamModel::Text(std::string_view s) const {
  return tok_->EncodeText(s);
}

std::string StreamModel::TokenBytes(std::int32_t id) const {
  return tok_->TokenBytes(id);
}

std::vector<std::int32_t> StreamModel::UserTurnIds(
    std::span<const Message> messages) const {
  if (messages.empty())
    throw std::invalid_argument("the conversation has no messages");
  if (messages.back().role != "user")
    throw std::invalid_argument(
        "the user turn must end with a user message (got \"" +
        messages.back().role + "\")");
  std::vector<std::int32_t> ids;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const Message& m = messages[i];
    if (m.role != "system" && m.role != "user" && m.role != "assistant")
      throw std::invalid_argument("unsupported role \"" + m.role +
                                  "\" (use system, user or assistant)");
    ids.push_back(im_start_);
    for (const std::int32_t id : Text(m.role + "\n" + m.content))
      ids.push_back(id);
    ids.push_back(im_end_);
    if (i + 1 < messages.size())
      for (const std::int32_t id : Text("\n"))
        ids.push_back(id);
  }
  return ids;
}

std::vector<HeadOutput> StreamModel::Run(backbone::SequenceState& state,
                                         std::span<const std::int32_t> ids,
                                         Stack stack, bool all_rows,
                                         int max_rows) {
  std::vector<HeadOutput> out;
  if (ids.empty())
    return out;
  const std::size_t H = static_cast<std::size_t>(backbone_->config().hidden);
  // A backend that keeps no K/V (hip) re-runs the whole sequence in every
  // Forward, so splitting `ids` into forwards of `max_rows` rows would pay
  // for the sequence once per chunk: it takes all the rows in one forward.
  const bool split = max_rows > 0 && backbone_->KeepsKv();
  const std::size_t step =
      split ? static_cast<std::size_t>(max_rows) : ids.size();
  std::vector<float> hidden;
  std::vector<int> keep;
  for (std::size_t c0 = 0; c0 < ids.size(); c0 += step) {
    const std::size_t n = std::min(step, ids.size() - c0);
    const bool last_chunk = c0 + n == ids.size();
    keep.clear();
    if (all_rows) {
      for (std::size_t r = 0; r < n; ++r)
        keep.push_back(static_cast<int>(r));
    } else if (last_chunk) {
      keep.push_back(static_cast<int>(n - 1));
    }
    hidden.assign(keep.size() * H, 0.0F);
    if (!backbone_->Forward(state, ids.subspan(c0, n), keep, hidden.data()))
      throw std::runtime_error("cancelled");
    ++forwards_;
    if (all_rows)
      widest_ = std::max(widest_, static_cast<int>(n));
    for (std::size_t r = 0; r < keep.size(); ++r)
      out.push_back(heads_->Apply(stack, hidden.data() + r * H));
  }
  return out;
}

std::string StreamModel::Describe() const {
  return backbone_->Describe() + "; heads: query " +
         std::to_string(heads_config().query_risk.size()) + "/" +
         std::to_string(heads_config().query_category.size()) +
         ", response " + std::to_string(heads_config().response_risk.size()) +
         "/" + std::to_string(heads_config().response_category.size()) +
         ", inner " + std::to_string(heads_config().inner);
}

}  // namespace gufo::models::qwen3_guard::stream
