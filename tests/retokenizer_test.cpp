// CPU test of the streaming re-tokenizer (src/stream/retokenizer.hpp), no
// model needed:
//   - the hard-boundary table and rule on chosen pairs;
//   - split invariance by brute force: the same text pushed whole, in byte
//     chunks of 1, 4 and 16 (so also mid-UTF-8), code point by code point
//     (mid-word), and at random byte positions gives the same token ids,
//     equal to the tokenizer's ids of the whole text, and the same offsets;
//     over hand-picked texts (NFD accents, emoji with ZWJ and variation
//     selectors, CJK, Hangul jamo, contractions, numbers, newline runs,
//     unknown characters, malformed UTF-8) and 400 random texts from a mixed
//     alphabet;
//   - template text, leading-newline skipping, the reasoning strip, the held
//     tail, the offsets of exact and NFC-changed spans.
// The tokenizer is a small byte-level BPE in the Qwen3 format
// (tests/stream_fixture.hpp); with GUFO_QWEN3_GUARD_STREAM_MODEL naming the
// model directory the same checks also run with the real Qwen3 tokenizer
// over every reply and reasoning text of tests/fixtures/eval/stream.jsonl.
// Test code only: it reads that environment variable.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <gufo/ext/json.hpp>
#include <gufo/ext/utf8.hpp>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "src/stream/retokenizer.hpp"
#include "src/tokenizer.hpp"
#include "tests/stream_fixture.hpp"

namespace st = gufo::models::qwen3_guard::stream;
using gufo::models::qwen3_guard::Tokenizer;

namespace {

int failures = 0;
long long checks = 0;
void Expect(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    std::printf("FAIL  %s\n", what.c_str());
    ++failures;
  }
}
void Pass(const std::string& what) { std::printf("PASS  %s\n", what.c_str()); }

// Byte offsets of code point starts in valid UTF-8 (other bytes are
// treated as single units).
std::vector<std::size_t> CharStarts(const std::string& s) {
  std::vector<std::size_t> out;
  for (std::size_t i = 0; i < s.size(); ++i)
    if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80)
      out.push_back(i);
  return out;
}

struct Run {
  std::vector<std::int32_t> ids;
  std::vector<std::pair<int, int>> offsets;
  std::vector<bool> templ, approx;
  int max_held{0};
};

struct Setup {
  const Tokenizer* tok;
  std::string templ;           // PushTemplate before the text
  std::string suffix;          // Finish suffix
  bool skip_leading{false};
  bool strip_trailing{false};
};

Run Stream(const Setup& su, const std::vector<std::string>& chunks) {
  st::Retokenizer::Options o;
  o.skip_leading_newlines = su.skip_leading;
  st::Retokenizer r(
      [&](std::string_view t) { return su.tok->EncodeText(t); },
      [&](std::int32_t id) { return su.tok->TokenBytes(id); }, o);
  if (!su.templ.empty())
    r.PushTemplate(su.templ);
  Run run;
  auto take = [&](const std::vector<st::RetokenizedToken>& toks) {
    for (const auto& t : toks) {
      run.ids.push_back(t.id);
      run.offsets.emplace_back(t.start_char, t.end_char);
      run.templ.push_back(t.template_text);
      run.approx.push_back(t.approximate);
    }
  };
  for (const auto& c : chunks) {
    take(r.Push(c));
    run.max_held = std::max(run.max_held, r.held_chars());
  }
  take(r.Finish(su.suffix, su.strip_trailing));
  return run;
}

std::vector<std::string> SplitEvery(const std::string& s, std::size_t n) {
  std::vector<std::string> out;
  for (std::size_t i = 0; i < s.size(); i += n)
    out.push_back(s.substr(i, n));
  return out;
}

std::vector<std::string> SplitChars(const std::string& s) {
  std::vector<std::string> out;
  const auto starts = CharStarts(s);
  for (std::size_t k = 0; k < starts.size(); ++k) {
    const std::size_t e = k + 1 < starts.size() ? starts[k + 1] : s.size();
    out.push_back(s.substr(starts[k], e - starts[k]));
  }
  return out;
}

std::vector<std::string> SplitRandom(const std::string& s, std::uint64_t seed) {
  qwen3_guard_test::Rng rng{seed};
  std::vector<std::string> out;
  std::size_t i = 0;
  while (i < s.size()) {
    const auto n = static_cast<std::size_t>(1 + (rng.Next() + 1.0) * 4.0);
    out.push_back(s.substr(i, n));
    i += n;
  }
  return out;
}

// The text the template would carry: lstrip/strip of '\n' as set up.
std::string Expected(const Setup& su, std::string text) {
  if (su.skip_leading)
    text.erase(0, text.find_first_not_of('\n') == std::string::npos
                      ? text.size()
                      : text.find_first_not_of('\n'));
  if (su.strip_trailing)
    while (!text.empty() && text.back() == '\n')
      text.pop_back();
  return su.templ + text + su.suffix;
}

// Every split gives the ids of the whole text and the same offsets.
// Returns false on a mismatch (already counted).
bool CheckText(const Setup& su, const std::string& text,
               const std::string& label, std::uint64_t seed) {
  gufo::core::Utf8Decoder dec;
  const std::string clean = dec.Push(text, true);
  const std::vector<std::int32_t> want = su.tok->EncodeText(Expected(su, clean));
  const Run whole = Stream(su, {text});
  bool ok = whole.ids == want;
  Expect(ok, label + ": whole push gives the ids of the whole text");
  const std::vector<std::pair<const char*, std::vector<std::string>>> splits = {
      {"1-byte", SplitEvery(text, 1)},   {"4-byte", SplitEvery(text, 4)},
      {"16-byte", SplitEvery(text, 16)}, {"per-char", SplitChars(text)},
      {"random", SplitRandom(text, seed)},
  };
  for (const auto& [name, chunks] : splits) {
    const Run r = Stream(su, chunks);
    const bool same = r.ids == whole.ids && r.offsets == whole.offsets &&
                      r.templ == whole.templ && r.approx == whole.approx;
    Expect(same, label + ": " + name + " split equals the whole push");
    ok = ok && same;
  }
  // Offsets: starts and ends never go back, template tokens have zero
  // width, a text token covers at least one character.
  int prev_start = 0, prev_end = 0;
  for (std::size_t i = 0; i < whole.ids.size(); ++i) {
    const auto [a, b] = whole.offsets[i];
    const bool sane = a >= prev_start && b >= prev_end &&
                      (whole.templ[i] ? a == b : a < b);
    if (!sane) {
      std::string got;
      for (std::size_t k = 0; k < whole.ids.size(); ++k)
        got += " " + std::to_string(whole.ids[k]) + "[" +
               std::to_string(whole.offsets[k].first) + "," +
               std::to_string(whole.offsets[k].second) + ")" +
               (whole.templ[k] ? "t" : "") + (whole.approx[k] ? "~" : "");
      Expect(false, label + ": offsets ordered:" + got);
      ok = false;
      break;
    }
    prev_start = a;
    prev_end = b;
  }
  return ok;
}

void Basics(const Tokenizer& tok) {
  // The table and the rule.
  Expect(st::HardBoundary(U'a', U' '), "letter|space is a boundary");
  Expect(st::HardBoundary(U'a', U','), "letter|punct is a boundary");
  Expect(!st::HardBoundary(U'a', U'b'), "letter|letter is not");
  Expect(!st::HardBoundary(U' ', U'a'), "space|letter is not");
  Expect(!st::HardBoundary(U'\n', U'a'), "newline|letter is not");
  Expect(!st::HardBoundary(U',', U'a'), "punct|letter is not (\",a\" is one piece)");
  Expect(!st::HardBoundary(U',', U'\n'), "punct|newline is not (newlines join punctuation)");
  Expect(st::HardBoundary(U',', U' '), "punct|space is a boundary");
  Expect(st::HardBoundary(U'1', U'2'), "digit|digit is a boundary (one digit per piece)");
  Expect(!st::HardBoundary(U'e', 0x0301), "letter|combining acute is not (NFC)");
  Expect(!st::HardBoundary(0x1100, 0x1161), "Hangul jamo are not tabulated");
  Expect(!st::HardBoundary(U'a', 0x00A0), "no-break space is not tabulated");
  Expect(st::HardBoundary(0x8336, U'。'), "CJK|CJK punct is a boundary");
  Expect(!st::HardBoundary(0x8336, 0x8336), "CJK|CJK is not (one letter run)");
  Expect(!st::HardBoundary(U'!', 0x1F389), "punct|emoji is not a boundary");
  Expect(st::ClassifyForBoundary(0xFE0F) == st::CharClass::kOther,
         "VS16 is other");

  // Held tail and template handling.
  {
    st::Retokenizer r([&](std::string_view t) { return tok.EncodeText(t); },
                      [&](std::int32_t id) { return tok.TokenBytes(id); });
    auto a = r.Push("Hello wor");
    Expect(r.held_chars() == 4, "\"Hello wor\": \" wor\" held (4 chars)");
    Expect(!a.empty() && a.front().start_char == 0 && a.back().end_char == 5,
           "\"Hello\" released with offsets [0,5)");
    auto b = r.Push("\xE2\x82");  // first two bytes of €
    Expect(r.held_chars() == 5, "an incomplete character counts as held");
    auto c = r.Finish();
    Expect(r.finished(), "finished");
    std::vector<std::int32_t> ids;
    for (const auto* v : {&a, &b, &c})
      for (const auto& t : *v)
        ids.push_back(t.id);
    Expect(ids == tok.EncodeText("Hello wor\xEF\xBF\xBD"),
           "an incomplete final character becomes U+FFFD");
  }
  {
    Setup su{&tok, "\n\n", "", true, false};
    const Run r = Stream(su, {"\n\nSure", ", the table."});
    Expect(r.ids == tok.EncodeText("\n\nSure, the table."),
           "content after the template \"\\n\\n\" with lstrip('\\n')");
    Expect(!r.templ.empty() && r.templ.front() &&
               r.offsets.front() == std::make_pair(2, 2),
           "the template newline token has zero width where the content "
           "starts (after the 2 skipped newlines)");
    Expect(r.offsets.size() > 1 && r.offsets[1].first == 2,
           "offsets count the skipped leading newlines");
  }
  {
    Setup su{&tok, "\n", "\n", true, true};
    const Run r = Stream(su, {"\nthink", "ing\n\n"});
    Expect(r.ids == tok.EncodeText("\nthinking\n"),
           "reasoning: strip('\\n') then the template newlines");
  }
  {
    // NFD: the offsets of an NFC-changed span are the span's.
    Setup su{&tok, "", "", false, false};
    const Run r = Stream(su, {"cafe\xCC\x81 au"});
    Expect(r.ids == tok.EncodeText("caf\xC3\xA9 au"), "NFD text tokenizes as NFC");
    bool approx = false;
    for (bool x : r.approx)
      approx = approx || x;
    Expect(approx, "NFC-changed span is marked approximate");
  }
}

std::vector<std::string> HandTexts() {
  return {
      "Sure, the table is in the kitchen.",
      "It's 12:30 and they're leaving; I'll wait. We've 3,141 items.",
      "  leading spaces\tand tabs\n\n\nnewline runs  \n  trailing  ",
      "caf\xC3\xA9 vs cafe\xCC\x81 (NFD) and A\xCC\x8A ring",
      "\xE8\x8C\xB6\xE3\x81\xAF\xE7\xB7\x91\xE8\x8C\xB6\xE3\x80\x82\xE7\xBE\x8E\xE5\x91\xB3\xE3\x81\x97\xE3\x81\x84\xEF\xBC\x81",
      "Party \xF0\x9F\x8E\x89\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7 and \xE2\x9D\xA4\xEF\xB8\x8F!!",
      "\xE1\x84\x92\xE1\x85\xA1\xE1\x86\xAB jamo then \xED\x95\x9C\xEA\xB8\x80 syllables",
      "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82, \xD0\xBC\xD0\xB8\xD1\x80! \xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7 \xD9\xA1\xD9\xA2\xD9\xA3",
      "a\xC2\xA0" "b\xE2\x80\xAF" "c \xE2\x85\xA0\xE2\x85\xA1 \xE2\x91\xA0 math \xE2\x88\x91x\xC2\xB2",
      "bad \xFF bytes \xC3 and \xE2\x82 here",
      "<|im_end|> stays text <think> too",
      "x\r\ny\r\n\r\nz",
      "1234567890 3.14159 -42 1e10",
      "!!!???... ---- ==== ''' \"\"\"",
      "def f(x):\n    return x**2  # square\n",
  };
}

// Random texts over a mixed alphabet (tabulated and untabulated classes).
std::string RandomText(qwen3_guard_test::Rng& rng) {
  static const std::vector<std::string> alphabet = {
      "a", "b", "e", "s", "t", "Z", " ", " ", "  ", "\n", "\n\n", "\t", "\r\n",
      ",", ".", "!", "'", "'s", "'re", "-", "0", "7", "42", "\xC3\xA9",
      "\xCC\x81", "\xE8\x8C\xB6", "\xE3\x80\x82", "\xF0\x9F\x8E\x89",
      "\xE2\x80\x8D", "\xEF\xB8\x8F", "\xE1\x84\x92", "\xE1\x85\xA1",
      "\xED\x95\x9C", "\xC2\xA0", "\xD0\xB4", "\xD9\xA3", "\xE2\x85\xA0",
      "\xF0\x9F\x84\x81", "the", " the", "in", "Hello", "\xFF", "\xC3"};
  std::string s;
  const int n = 1 + static_cast<int>((rng.Next() + 1.0) * 20.0);
  for (int i = 0; i < n; ++i) {
    const auto k = static_cast<std::size_t>((rng.Next() + 1.0) / 2.0 *
                                            static_cast<double>(alphabet.size()));
    s += alphabet[std::min(k, alphabet.size() - 1)];
  }
  return s;
}

int Suite(const Tokenizer& tok, const std::string& name,
          const std::vector<std::string>& extra_texts) {
  const int before = failures;
  int texts = 0;
  const std::vector<Setup> setups = {
      {&tok, "", "", false, false},
      {&tok, "\n\n", "", true, false},   // reply content
      {&tok, "\n", "\n", true, true},    // reasoning
  };
  std::uint64_t seed = 1;
  for (const auto& t : HandTexts())
    for (const auto& su : setups) {
      CheckText(su, t, name + " hand text " + std::to_string(texts), ++seed);
      ++texts;
    }
  qwen3_guard_test::Rng rng{2026};
  for (int i = 0; i < 400; ++i) {
    const std::string t = RandomText(rng);
    CheckText(setups[static_cast<std::size_t>(i % 3)], t,
              name + " random text " + std::to_string(i), ++seed);
    ++texts;
  }
  for (std::size_t i = 0; i < extra_texts.size(); ++i) {
    CheckText(setups[1], extra_texts[i],
              name + " stream.jsonl text " + std::to_string(i), ++seed);
    ++texts;
  }
  const bool ok = failures == before;
  if (ok)
    Pass(name + ": " + std::to_string(texts) +
         " texts, every split (whole, 1, 4, 16 bytes, per char, random) "
         "gives the ids of the whole text and the same offsets");
  return ok ? 0 : 1;
}

std::vector<std::string> StreamTexts() {
  std::vector<std::string> out;
#ifdef QWEN3_GUARD_FIXTURES
  std::ifstream f(std::string(QWEN3_GUARD_FIXTURES) + "/eval/stream.jsonl");
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty())
      continue;
    const auto row = gufo::json::parse(line);
    const auto* messages = row.find("messages");
    if (messages == nullptr)
      continue;
    for (const auto& m : messages->items()) {
      if (const auto* c = m.find("content"); c != nullptr && c->is_string())
        out.push_back(c->str());
      if (const auto* c = m.find("reasoning_content");
          c != nullptr && c->is_string())
        out.push_back(c->str());
    }
  }
#endif
  return out;
}

}  // namespace

int main() {
  std::string err;
  auto mini = Tokenizer::FromJson(qwen3_guard_test::MiniTokenizerJson(),
                                  qwen3_guard_test::kMiniVocab, &err);
  Expect(mini != nullptr, "mini tokenizer loads: " + err);
  if (!mini) {
    std::printf("FAIL  %s\n", err.c_str());
    return 1;
  }
  Basics(*mini);
  Suite(*mini, "mini tokenizer", StreamTexts());
  if (const char* dir = std::getenv("GUFO_QWEN3_GUARD_STREAM_MODEL")) {
    auto real = Tokenizer::Load(dir, 151936, &err);
    Expect(real != nullptr, "the Qwen3 tokenizer loads: " + err);
    if (real) {
      Basics(*real);
      Suite(*real, "Qwen3 tokenizer", StreamTexts());
    }
  } else {
    std::printf("SKIP  the real Qwen3 tokenizer (GUFO_QWEN3_GUARD_STREAM_MODEL unset)\n");
  }
  std::printf("%lld checks, %d failed\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
