// Adapted from gufo src/models/qwen3_reranker/prompt.cpp at 06aea4c2 (MIT,
// gufo contributors); see tokenizer.hpp for what changed.
#include "src/tokenizer.hpp"

#include <fstream>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <sstream>

namespace gufo::models::qwen3_guard {
namespace {

std::vector<std::int32_t> EncodeWith(
    const gufo::tokenization::QwenTokenizer& tok, std::string_view text,
    bool control_tokens) {
  gufo::tokenization::TokenizerOptions o;
  o.add_bos = false;
  o.add_eos = false;
  o.parse_special_tokens = control_tokens;
  const auto ids = tok.Encode(text, o);
  return std::vector<std::int32_t>(ids.begin(), ids.end());
}

}  // namespace

Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;

std::unique_ptr<Tokenizer> Tokenizer::FromJson(std::string_view json,
                                               std::size_t vocab,
                                               std::string* err) {
  std::string msg;
  auto tok = gufo::tokenization::QwenTokenizer::CreateFromTokenizerJson(
      json, vocab, &msg);
  if (!tok) {
    if (err != nullptr)
      *err = "tokenizer.json: " + msg;
    return nullptr;
  }
  std::unique_ptr<Tokenizer> t(new Tokenizer());
  t->tok_ = std::move(tok);
  const auto im_end = t->Control("<|im_end|>");
  const auto eot = t->Control("<|endoftext|>");
  if (!im_end || !eot || !t->Control("<|im_start|>")) {
    if (err != nullptr)
      *err = "tokenizer.json lacks the Qwen control tokens";
    return nullptr;
  }
  t->im_end_ = *im_end;
  t->end_of_text_ = *eot;
  return t;
}

std::unique_ptr<Tokenizer> Tokenizer::Load(const std::string& model_dir,
                                           std::size_t vocab,
                                           std::string* err) {
  std::ifstream f(model_dir + "/tokenizer.json", std::ios::binary);
  if (!f) {
    if (err != nullptr)
      *err = "cannot read " + model_dir + "/tokenizer.json";
    return nullptr;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  return FromJson(ss.str(), vocab, err);
}

std::vector<std::int32_t> Tokenizer::EncodeTemplate(
    std::string_view text) const {
  return EncodeWith(*tok_, text, true);
}

std::vector<std::int32_t> Tokenizer::EncodeText(std::string_view text) const {
  return EncodeWith(*tok_, text, false);
}

std::string Tokenizer::Decode(std::span<const std::int32_t> ids) const {
  std::vector<gufo::tokenization::TokenId> v;
  v.reserve(ids.size());
  for (const std::int32_t id : ids)
    v.push_back(static_cast<gufo::tokenization::TokenId>(id));
  return tok_->Decode(v);
}

std::string Tokenizer::TokenBytes(std::int32_t id) const {
  return tok_->DecodeTokenCopy(static_cast<gufo::tokenization::TokenId>(id));
}

std::optional<std::int32_t> Tokenizer::Control(std::string_view token) const {
  const auto id = tok_->FindSpecialToken(token);
  if (!id)
    return std::nullopt;
  return static_cast<std::int32_t>(*id);
}

bool Tokenizer::IsStop(std::int32_t id) const {
  return id == im_end_ || id == end_of_text_;
}

}  // namespace gufo::models::qwen3_guard
