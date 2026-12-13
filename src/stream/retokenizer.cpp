// Written for this extension; see retokenizer.hpp.
#include "src/stream/retokenizer.hpp"

#include <algorithm>
#include <gufo/ext/utf8.hpp>
#include <stdexcept>
#include <utility>

namespace gufo::models::qwen3_guard::stream {
namespace {

struct Range {
  char32_t lo, hi;
  CharClass cls;
};

// Starters with a fixed general category and White_Space value that never
// take part in an NFC composition as the second character and are left
// unchanged by NFC. Everything else is kUnknown. Ranges are ascending.
constexpr Range kRanges[] = {
    {0x00A1, 0x00A9, CharClass::kOther},   // ¡ ¢ £ ¤ ¥ ¦ § ¨ ©
    {0x00AA, 0x00AA, CharClass::kLetter},  // ª
    {0x00AB, 0x00B1, CharClass::kOther},   // « ¬ soft hyphen ® ¯ ° ±
    {0x00B2, 0x00B3, CharClass::kNumber},  // ² ³
    {0x00B4, 0x00B4, CharClass::kOther},   // ´
    {0x00B5, 0x00B5, CharClass::kLetter},  // µ
    {0x00B6, 0x00B8, CharClass::kOther},   // ¶ · ¸
    {0x00B9, 0x00B9, CharClass::kNumber},  // ¹
    {0x00BA, 0x00BA, CharClass::kLetter},  // º
    {0x00BB, 0x00BB, CharClass::kOther},   // »
    {0x00BC, 0x00BE, CharClass::kNumber},  // ¼ ½ ¾
    {0x00BF, 0x00BF, CharClass::kOther},   // ¿
    {0x00C0, 0x00D6, CharClass::kLetter},
    {0x00D7, 0x00D7, CharClass::kOther},   // ×
    {0x00D8, 0x00F6, CharClass::kLetter},
    {0x00F7, 0x00F7, CharClass::kOther},   // ÷
    {0x00F8, 0x024F, CharClass::kLetter},  // Latin-1, Extended-A and -B
    {0x0391, 0x03A1, CharClass::kLetter},  // Greek capitals
    {0x03A3, 0x03A9, CharClass::kLetter},
    {0x03B1, 0x03C9, CharClass::kLetter},  // Greek small letters
    {0x0401, 0x0401, CharClass::kLetter},  // Ё
    {0x0410, 0x044F, CharClass::kLetter},  // Cyrillic А-я
    {0x0451, 0x0451, CharClass::kLetter},  // ё
    {0x05D0, 0x05EA, CharClass::kLetter},  // Hebrew letters
    {0x060C, 0x060C, CharClass::kOther},   // Arabic comma
    {0x061B, 0x061B, CharClass::kOther},   // Arabic semicolon
    {0x061F, 0x061F, CharClass::kOther},   // Arabic question mark
    {0x0620, 0x064A, CharClass::kLetter},  // Arabic letters and tatweel
    {0x0660, 0x0669, CharClass::kNumber},  // Arabic-Indic digits
    {0x06F0, 0x06F9, CharClass::kNumber},  // Extended Arabic-Indic digits
    {0x200B, 0x200D, CharClass::kOther},   // zero-width space and joiners
    {0x2010, 0x2027, CharClass::kOther},   // dashes, quotes, bullets, …
    {0x2030, 0x205E, CharClass::kOther},
    {0x2600, 0x2775, CharClass::kOther},   // symbols and dingbats
    {0x3000, 0x3000, CharClass::kSpace},   // ideographic space
    {0x3001, 0x3003, CharClass::kOther},   // 、。〃
    {0x3008, 0x3011, CharClass::kOther},   // CJK brackets
    {0x3014, 0x301F, CharClass::kOther},
    {0x3041, 0x3096, CharClass::kLetter},  // Hiragana
    {0x30A1, 0x30FA, CharClass::kLetter},  // Katakana
    {0x30FB, 0x30FB, CharClass::kOther},   // ・
    {0x30FC, 0x30FC, CharClass::kLetter},  // ー
    {0x3400, 0x4DB5, CharClass::kLetter},  // CJK Extension A
    {0x4E00, 0x9FEF, CharClass::kLetter},  // CJK Unified Ideographs
    {0xAC00, 0xD7A3, CharClass::kLetter},  // Hangul syllables
    {0xFE00, 0xFE0F, CharClass::kOther},   // variation selectors
    {0xFF01, 0xFF0F, CharClass::kOther},   // fullwidth punctuation
    {0xFF10, 0xFF19, CharClass::kNumber},  // fullwidth digits
    {0xFF1A, 0xFF20, CharClass::kOther},
    {0xFF21, 0xFF3A, CharClass::kLetter},  // fullwidth Latin
    {0xFF3B, 0xFF40, CharClass::kOther},
    {0xFF41, 0xFF5A, CharClass::kLetter},
    {0xFF5B, 0xFF5E, CharClass::kOther},
    {0x1F000, 0x1FAFF, CharClass::kOther},  // emoji and pictographs
};

void AppendUtf8(char32_t c, std::string* out) {
  if (c < 0x80) {
    out->push_back(static_cast<char>(c));
  } else if (c < 0x800) {
    out->push_back(static_cast<char>(0xC0 | (c >> 6)));
    out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else if (c < 0x10000) {
    out->push_back(static_cast<char>(0xE0 | (c >> 12)));
    out->push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else {
    out->push_back(static_cast<char>(0xF0 | (c >> 18)));
    out->push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (c & 0x3F)));
  }
}

// Code points of valid UTF-8 (what Utf8Decoder emits) with their lengths.
std::vector<std::pair<char32_t, std::size_t>> CodePoints(std::string_view s) {
  std::vector<std::pair<char32_t, std::size_t>> out;
  std::size_t i = 0;
  while (i < s.size()) {
    const auto b = static_cast<unsigned char>(s[i]);
    std::size_t n = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
    n = std::min(n, s.size() - i);
    char32_t c = n == 1 ? b : n == 2 ? (b & 0x1F) : n == 3 ? (b & 0x0F) : (b & 0x07);
    for (std::size_t k = 1; k < n; ++k)
      c = (c << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    out.emplace_back(c, n);
    i += n;
  }
  return out;
}

}  // namespace

CharClass ClassifyForBoundary(char32_t c) {
  if (c < 0x80) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
      return CharClass::kLetter;
    if (c >= '0' && c <= '9')
      return CharClass::kNumber;
    if (c == ' ' || c == '\t')
      return CharClass::kSpace;
    if (c == '\n' || c == '\r')
      return CharClass::kNewline;
    if (c >= 0x21 && c <= 0x7E)
      return CharClass::kOther;
    return CharClass::kUnknown;  // other controls, \v, \f
  }
  const auto* end = std::end(kRanges);
  const auto* it = std::upper_bound(
      std::begin(kRanges), end, c,
      [](char32_t v, const Range& r) { return v < r.lo; });
  if (it == std::begin(kRanges))
    return CharClass::kUnknown;
  --it;
  return c <= it->hi ? it->cls : CharClass::kUnknown;
}

bool HardBoundary(char32_t before, char32_t after) {
  const CharClass a = ClassifyForBoundary(before);
  const CharClass b = ClassifyForBoundary(after);
  if (a == CharClass::kUnknown || b == CharClass::kUnknown)
    return false;
  switch (a) {
    case CharClass::kNumber:
      return true;
    case CharClass::kLetter:
      return b != CharClass::kLetter;
    case CharClass::kOther:
      return b == CharClass::kNumber || b == CharClass::kSpace;
    default:
      return false;
  }
}

Retokenizer::Retokenizer(Encoder encode, TokenText token_text)
    : Retokenizer(std::move(encode), std::move(token_text), Options{}) {}

Retokenizer::Retokenizer(Encoder encode, TokenText token_text, Options options)
    : encode_(std::move(encode)),
      token_text_(std::move(token_text)),
      options_(options) {}

int Retokenizer::held_chars() const {
  return chars_ - released_chars_ + (partial_.empty() ? 0 : 1);
}

void Retokenizer::Append(std::string_view utf8, bool template_text) {
  for (const auto& [c, n] : CodePoints(utf8)) {
    if (!template_text) {
      if (leading_ && options_.skip_leading_newlines && c == U'\n') {
        ++chars_;
        ++released_chars_;
        continue;
      }
      leading_ = false;
    }
    cp_byte_.push_back(pending_.size());
    cps_.push_back(c);
    AppendUtf8(c, &pending_);
    byte_char_.resize(pending_.size(), template_text ? -1 : chars_);
    if (!template_text)
      ++chars_;
  }
}

void Retokenizer::PushTemplate(std::string_view text) {
  if (finished_)
    throw std::logic_error("the re-tokenizer has finished");
  Append(text, true);
}

std::vector<RetokenizedToken> Retokenizer::Push(std::string_view bytes) {
  if (finished_)
    throw std::logic_error("the re-tokenizer has finished");
  // Complete characters of partial_ + bytes; an incomplete tail stays in
  // partial_ (Utf8Decoder keeps the same bytes internally; this copy only
  // tells held_chars() about it).
  gufo::core::Utf8Decoder decoder;
  std::size_t consumed = 0;
  const std::string input = partial_ + std::string(bytes);
  const std::string text =
      decoder.Push(input, false, [&](std::size_t in, std::size_t) { consumed += in; });
  partial_ = input.substr(consumed);
  Append(text, false);
  for (std::size_t j = std::max<std::size_t>(scanned_, 1); j < cps_.size(); ++j)
    if (HardBoundary(cps_[j - 1], cps_[j]))
      bounds_.push_back(j);
  scanned_ = std::max<std::size_t>(cps_.size(), 1);
  if (bounds_.empty())
    return {};
  auto out = Release(bounds_.back());
  scanned_ = std::max<std::size_t>(cps_.size(), 1);
  return out;
}

std::vector<RetokenizedToken> Retokenizer::Finish(std::string_view suffix,
                                                  bool strip_trailing_newlines) {
  if (finished_)
    throw std::logic_error("the re-tokenizer has finished");
  if (!partial_.empty()) {
    gufo::core::Utf8Decoder decoder;
    const std::string text = decoder.Push(partial_, true);
    partial_.clear();
    Append(text, false);
  }
  if (strip_trailing_newlines) {
    while (!cps_.empty() && cps_.back() == U'\n' &&
           byte_char_[cp_byte_.back()] >= 0) {
      pending_.resize(cp_byte_.back());
      byte_char_.resize(pending_.size());
      cps_.pop_back();
      cp_byte_.pop_back();
    }
    // A boundary before a dropped newline now lies at or past the end.
    std::erase_if(bounds_, [&](std::size_t j) { return j >= cps_.size(); });
  }
  Append(suffix, true);
  finished_ = true;
  auto out = Release(cps_.size());
  released_chars_ = chars_;
  return out;
}

void Retokenizer::Encode(std::size_t b0, std::size_t b1,
                         std::vector<RetokenizedToken>* out,
                         int* cursor) const {
  if (b1 <= b0)
    return;
  const std::string_view span(pending_.data() + b0, b1 - b0);
  const std::vector<std::int32_t> ids = encode_(span);
  std::vector<std::string> pieces;
  pieces.reserve(ids.size());
  std::string joined;
  for (const std::int32_t id : ids) {
    pieces.push_back(token_text_(id));
    joined += pieces.back();
  }
  const bool exact = joined == span;
  int first = -1, last = -1;
  for (std::size_t b = b0; b < b1; ++b) {
    if (byte_char_[b] >= 0) {
      if (first < 0)
        first = byte_char_[b];
      last = byte_char_[b];
    }
  }
  std::size_t pos = b0;
  for (std::size_t t = 0; t < ids.size(); ++t) {
    RetokenizedToken tok;
    tok.id = ids[t];
    int lo = -1, hi = -1;
    if (exact) {
      const std::size_t e = pos + pieces[t].size();
      for (std::size_t b = pos; b < e; ++b) {
        if (byte_char_[b] >= 0) {
          if (lo < 0)
            lo = byte_char_[b];
          hi = byte_char_[b];
        }
      }
      pos = e;
    } else {
      tok.approximate = true;
      lo = first;
      hi = last;
    }
    if (lo < 0) {
      // Template text only: zero width where the text before it ends.
      tok.start_char = tok.end_char = *cursor;
      tok.template_text = true;
    } else {
      tok.start_char = lo;
      tok.end_char = hi + 1;
      *cursor = hi + 1;
    }
    out->push_back(tok);
  }
  if (last >= 0)
    *cursor = last + 1;
}

std::vector<RetokenizedToken> Retokenizer::Release(std::size_t cps) {
  const std::size_t ncp = std::min(cps, cps_.size());
  const std::size_t nbytes = ncp >= cps_.size() ? pending_.size() : cp_byte_[ncp];
  std::vector<RetokenizedToken> out;
  int cursor = released_chars_;
  std::size_t b0 = 0;
  for (const std::size_t j : bounds_) {
    if (j > ncp)
      break;
    const std::size_t b1 = cp_byte_[j];
    Encode(b0, b1, &out, &cursor);
    b0 = b1;
  }
  Encode(b0, nbytes, &out, &cursor);
  pending_.erase(0, nbytes);
  byte_char_.erase(byte_char_.begin(), byte_char_.begin() + static_cast<std::ptrdiff_t>(nbytes));
  cps_.erase(cps_.begin(), cps_.begin() + static_cast<std::ptrdiff_t>(ncp));
  cp_byte_.erase(cp_byte_.begin(), cp_byte_.begin() + static_cast<std::ptrdiff_t>(ncp));
  for (auto& b : cp_byte_)
    b -= nbytes;
  std::vector<std::size_t> kept;
  for (const std::size_t j : bounds_)
    if (j > ncp)
      kept.push_back(j - ncp);
  bounds_ = std::move(kept);
  int pending_real = 0;
  for (const std::size_t b : cp_byte_)
    pending_real += byte_char_[b] >= 0 ? 1 : 0;
  released_chars_ = chars_ - pending_real;
  return out;
}

}  // namespace gufo::models::qwen3_guard::stream
