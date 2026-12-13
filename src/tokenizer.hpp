// The Qwen3 tokenizer of the guard checkpoints (tokenizer.json, identical in
// Qwen3Guard-Gen-0.6B and Qwen3Guard-Stream-0.6B: 11,422,654 bytes, SHA-256
// aeb13307...dae4, the same file as Qwen3-Reranker-0.6B's).
//
// Adapted from PromptBuilder::Load/Encode/EncodeText in gufo
// src/models/qwen3_reranker/prompt.cpp at 06aea4c2 (MIT, gufo contributors):
// Gufo's Qwen tokenizer built from tokenizer.json, with template text (control
// tokens parsed) kept apart from request text (every byte is text). Changed:
// a standalone class with decoding and the stop tokens.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::tokenization {
class QwenTokenizer;
}

namespace gufo::models::qwen3_guard {

class Tokenizer {
public:
  // Loads <model_dir>/tokenizer.json, padding the table to `vocab` ids.
  static std::unique_ptr<Tokenizer> Load(const std::string& model_dir,
                                         std::size_t vocab, std::string* err);
  // From tokenizer.json text (tests).
  static std::unique_ptr<Tokenizer> FromJson(std::string_view json,
                                             std::size_t vocab,
                                             std::string* err);
  ~Tokenizer();
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  // Token ids of template text: control-token strings are control tokens.
  [[nodiscard]] std::vector<std::int32_t> EncodeTemplate(
      std::string_view text) const;
  // Token ids of request text: a control-token string is text.
  [[nodiscard]] std::vector<std::int32_t> EncodeText(
      std::string_view text) const;
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> ids) const;
  // The bytes one token stands for (a byte-level piece may hold part of a
  // UTF-8 character), for mapping tokens back to text offsets.
  [[nodiscard]] std::string TokenBytes(std::int32_t id) const;
  // The id of a control token such as "<|im_start|>".
  [[nodiscard]] std::optional<std::int32_t> Control(
      std::string_view token) const;
  // <|im_end|> or <|endoftext|>, the Gen checkpoint's eos_token_id list.
  [[nodiscard]] bool IsStop(std::int32_t id) const;

private:
  Tokenizer();
  std::unique_ptr<gufo::tokenization::QwenTokenizer> tok_;
  std::int32_t im_end_{-1}, end_of_text_{-1};
};

}  // namespace gufo::models::qwen3_guard
