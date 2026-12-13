// Qwen3Guard-Stream-0.6B over a backbone backend: the chat template's token
// ids for a streamed conversation, and the head stacks on each row.
//
// Token stream (the model card's Quickstart, tokenizer_config.json
// chat_template at 74e14791 with add_generation_prompt false and
// enable_thinking false; reproduced, not run):
//   user turn   [<|im_start|>] text("user\n" + content) [<|im_end|>]
//               (earlier messages first: system and user as
//               [<|im_start|>] text(role + "\n" + content) [<|im_end|>]
//               text("\n"), an earlier assistant reply the same way with
//               role "assistant"); read with the query stack at the last
//               row, the <|im_end|>;
//   reply       text("\n") [<|im_start|>] text("assistant\n") [<think>]
//               text("\n" + reasoning.strip("\n") + "\n") [</think>]
//               text("\n\n" + content.lstrip("\n")) [<|im_end|>] text("\n"),
//               every row read with the response stack, template rows
//               included, as the card's loop feeds them one by one.
// [x] is a control token, text(s) the plain-text ids of s: control-token
// strings inside a message stay text, as in the Gen prompt (docs/DESIGN.md
// "Prompt"). Without include_reasoning the reasoning is empty, which gives
// the template's own "<think>\n\n</think>\n\n".
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/backbone/backbone.hpp"
#include "src/stream/heads.hpp"
#include "src/stream/heads_config.hpp"

namespace gufo::models::qwen3_guard {
class Tokenizer;
}

namespace gufo::models::qwen3_guard::stream {

struct Message {
  std::string role;     // system, user or assistant
  std::string content;
  std::string reasoning;  // reasoning_content of an assistant message
};

class StreamModel {
public:
  struct Options {
    backbone::BackboneOptions backbone;
    // Backends built outside the backbone library (the npu device factory).
    backbone::BackendFactories factories;
  };

  // Loads config.json, model.safetensors (backbone without an output head,
  // then the heads) and tokenizer.json from `dir`.
  static std::unique_ptr<StreamModel> Load(const std::string& dir,
                                           const Options& options,
                                           std::string* err);
  ~StreamModel();

  [[nodiscard]] const HeadsConfig& heads_config() const;
  [[nodiscard]] const Heads& heads() const { return *heads_; }
  [[nodiscard]] const Tokenizer& tokenizer() const { return *tok_; }
  [[nodiscard]] backbone::Backbone& backbone() { return *backbone_; }

  // Ids of `messages` through the last message, which must be the user's.
  // Throws std::invalid_argument for another last role, an unsupported role,
  // or no messages.
  [[nodiscard]] std::vector<std::int32_t> UserTurnIds(
      std::span<const Message> messages) const;
  // text("\n") [<|im_start|>] text("assistant\n") [<think>]
  [[nodiscard]] const std::vector<std::int32_t>& ReplyOpenIds() const {
    return reply_open_;
  }
  [[nodiscard]] std::int32_t ThinkEndId() const { return think_end_; }
  [[nodiscard]] std::int32_t ImEndId() const { return im_end_; }
  [[nodiscard]] std::vector<std::int32_t> Text(std::string_view s) const;
  [[nodiscard]] std::string TokenBytes(std::int32_t id) const;

  // Runs `ids` on `state` in forwards of at most `max_rows` rows and applies
  // `stack` to every row (all_rows) or to the last one. A backend whose
  // KeepsKv() is false takes them in one forward whatever `max_rows` says
  // (each forward re-runs the whole sequence), with the kept rows equal to the
  // new rows. Throws std::invalid_argument when the state is full.
  [[nodiscard]] std::vector<HeadOutput> Run(backbone::SequenceState& state,
                                            std::span<const std::int32_t> ids,
                                            Stack stack, bool all_rows,
                                            int max_rows);

  // Instrumentation for tests: forwards run, and the most rows in one
  // forward that read every row (reply rows; a user-turn prefill reads one).
  [[nodiscard]] long long forwards() const { return forwards_; }
  [[nodiscard]] int widest_forward() const { return widest_; }
  [[nodiscard]] std::string Describe() const;

private:
  StreamModel();
  std::unique_ptr<Tokenizer> tok_;
  std::unique_ptr<backbone::Backbone> backbone_;
  std::unique_ptr<Heads> heads_;
  std::vector<std::int32_t> reply_open_;
  std::int32_t im_start_{-1}, im_end_{-1}, think_end_{-1};
  long long forwards_{0};
  int widest_{0};
};

}  // namespace gufo::models::qwen3_guard::stream
