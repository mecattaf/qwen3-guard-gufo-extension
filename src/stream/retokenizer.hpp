// Re-tokenizes streamed text into Qwen3 token ids, releasing only tokens
// that later text can no longer change.
//
// A reply from another model (Qwen3.8-Flash-Next has a different vocabulary;
// research note "Tokenizer question for Flash-Next") reaches the Stream guard
// as decoded text deltas. Qwen3Guard-Stream must see the Qwen3 tokens of the
// whole text, fed in order, so the adapter decodes the bytes, holds back the
// tail that could still tokenize differently, and releases the rest with the
// character offsets each token covers.
//
// When a token is final. The Qwen3 tokenizer normalizes to NFC, splits the
// text with a regular expression into pieces, and runs byte-level BPE inside
// each piece; tokens never cross a piece. A position b is a hard boundary
// when, whatever text follows, (1) NFC cannot merge across b and (2) the
// split puts a piece boundary at b. Then the ids of the whole text are the
// ids of text[:b] followed by the ids of text[b:], so text[:b] can be
// released. HardBoundary() decides this from the two code points around b
// and only for code points whose properties it knows for certain (ASCII,
// Latin-1, Latin Extended-A/B, basic Greek, Cyrillic, Hebrew and Arabic
// letters, CJK ideographs, kana, Hangul syllables, CJK and fullwidth
// punctuation, general punctuation, emoji and symbol blocks); for any other
// code point it answers no and the text waits for a later boundary or the
// end of the segment. The rule, with c1 before b and c2 after it:
//   - c1 is a number (the split's \p{N} pieces are one code point);
//   - c1 is a letter and c2 is not (a \p{L}+ run ends; a contraction such
//     as "'s" has already ended);
//   - c1 is other (punctuation, symbol, format) and c2 is a number or a
//     non-newline space (the punctuation run, which may only absorb
//     newlines, ends);
// and both are starters that never compose with a neighbour under NFC (no
// combining marks, no Hangul jamo). After whitespace or a newline there is
// never a hard boundary: a space joins the next word (" word") and newline
// runs merge. Released ids are therefore always a prefix of the ids of the
// complete text, so every split of the same text gives the same final ids
// (tests/retokenizer_test.cpp checks this by brute force).
//
// Bytes may end inside a UTF-8 character; the adapter waits for the rest
// (gufo::core::Utf8Decoder; a malformed sequence becomes U+FFFD). Offsets
// count Unicode code points of the text pushed into this adapter; template
// text added with PushTemplate counts no characters.
//
// Pattern credit: the split-invariance check follows the nemotron_asr gufo
// extension's resampler test (MIT, pattern only); written for this
// extension.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen3_guard::stream {

enum class CharClass : std::uint8_t {
  kUnknown,  // properties not tabulated here: never a hard boundary
  kLetter,
  kNumber,
  kSpace,    // whitespace other than \r and \n
  kNewline,  // \r or \n
  kOther,    // punctuation, symbols, format characters
};

// The class of `c` when it is one of the tabulated starters, else kUnknown.
[[nodiscard]] CharClass ClassifyForBoundary(char32_t c);
// True when no text after `after` can change how the text before it
// tokenizes (see the file comment).
[[nodiscard]] bool HardBoundary(char32_t before, char32_t after);

struct RetokenizedToken {
  std::int32_t id{0};
  // Code points [start_char, end_char) of the pushed text this token covers;
  // equal for a token made only of template text.
  int start_char{0};
  int end_char{0};
  bool template_text{false};
  // The NFC form of the text between this token's two surrounding hard
  // boundaries differs from its bytes, so the token gets that span's
  // offsets (the same for every split of the text).
  bool approximate{false};
};

class Retokenizer {
public:
  // Plain-text ids of a string (control-token strings stay text).
  using Encoder = std::function<std::vector<std::int32_t>(std::string_view)>;
  // The bytes a token stands for.
  using TokenText = std::function<std::string(std::int32_t)>;

  struct Options {
    // Drop '\n' code points that come before any other pushed code point
    // (the chat template's content.lstrip('\n')); they still count in the
    // offsets.
    bool skip_leading_newlines{false};
  };

  Retokenizer(Encoder encode, TokenText token_text);
  Retokenizer(Encoder encode, TokenText token_text, Options options);

  // Template text that tokenizes together with the text that follows it
  // (for example the "\n\n" after </think>); it counts no characters.
  void PushTemplate(std::string_view text);
  // Appends a delta of UTF-8 bytes, which may end inside a character, and
  // returns the tokens that became final, in order.
  [[nodiscard]] std::vector<RetokenizedToken> Push(std::string_view bytes);
  // Ends the segment: an incomplete trailing character becomes U+FFFD, the
  // held text is released, and `suffix` (template text, no characters) is
  // tokenized with it. With strip_trailing_newlines, '\n' code points at the
  // end of the pushed text are dropped first (the template's
  // reasoning_content.strip('\n')). The adapter accepts no text afterwards.
  [[nodiscard]] std::vector<RetokenizedToken> Finish(
      std::string_view suffix = {}, bool strip_trailing_newlines = false);

  // Code points received so far (complete ones).
  [[nodiscard]] int chars() const { return chars_; }
  // Code points received but not released yet (held back), including an
  // incomplete trailing character as one.
  [[nodiscard]] int held_chars() const;
  [[nodiscard]] bool finished() const { return finished_; }

private:
  void Append(std::string_view utf8, bool template_text);
  // Releases the first `cps` pending code points, tokenizing each span
  // between consecutive hard boundaries on its own (the same ids as the
  // whole, by the boundary rule).
  std::vector<RetokenizedToken> Release(std::size_t cps);
  void Encode(std::size_t b0, std::size_t b1,
              std::vector<RetokenizedToken>* out, int* cursor) const;

  Encoder encode_;
  TokenText token_text_;
  Options options_;
  std::string partial_;          // bytes of an incomplete trailing character
  std::string pending_;          // decoded text not released yet
  std::vector<int> byte_char_;   // per pending byte: its char index, or -1
  std::vector<char32_t> cps_;    // pending code points
  std::vector<std::size_t> cp_byte_;  // byte offset of each pending code point
  std::size_t scanned_{1};       // boundaries checked below this cp index
  std::vector<std::size_t> bounds_;  // hard boundaries (cp indices) pending
  int chars_{0};
  int released_chars_{0};        // chars before the pending text
  bool leading_{true};
  bool finished_{false};
};

}  // namespace gufo::models::qwen3_guard::stream
