// CPU test: the Gen prompt matches the model's own chat template.
//
//   qwen3_guard_prompt_test                rendered text of every case in
//                                          tests/fixtures/gen/render.json
//   qwen3_guard_prompt_test --model DIR    also token ids and label tokens
//                                          against the Hugging Face tokenizer
//
// Without --model it takes the model directory from
// GUFO_QWEN3_GUARD_GEN_MODEL when set (test code only). The fixture comes
// from tools/reference/gen_render.py (transformers' apply_chat_template and
// tokenizer), independently of the C++ template.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/gen/labels.hpp"
#include "src/gen/prompt.hpp"
#include "src/tokenizer.hpp"

using namespace gufo::models::qwen3_guard;
using namespace gufo::models::qwen3_guard::gen;
namespace json = gufo::json;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL  %s\n", what.c_str());
    ++failures;
  }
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

std::vector<Message> Messages(const json::Value& c) {
  std::vector<Message> out;
  for (const auto& m : c.find("messages")->items())
    out.push_back({m.member_str("role"), m.member_str("content")});
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model;
  if (const char* env = std::getenv("GUFO_QWEN3_GUARD_GEN_MODEL"))
    model = env;
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--model")
      model = argv[i + 1];

  const std::string path = std::string(QWEN3_GUARD_FIXTURES) + "/gen/render.json";
  const std::string text = Slurp(path);
  if (text.empty()) {
    std::printf("FAIL  cannot read %s\n", path.c_str());
    return 1;
  }
  const json::Value fixture = json::parse(text);
  const json::Value* cases = fixture.find("cases");
  std::size_t rendered = 0;
  for (const auto& c : cases->items()) {
    const auto msgs = Messages(c);
    const std::string id = c.member_str("id");
    Expect(Render(msgs) == c.member_str("text"), "rendered text, case " + id);
    Expect(std::string(ModeName(ModeOf(msgs))) == c.member_str("mode"),
           "mode, case " + id);
    ++rendered;
  }
  std::printf("render: %zu cases checked\n", rendered);

  if (model.empty()) {
    std::printf("token ids not checked (no --model / GUFO_QWEN3_GUARD_GEN_MODEL)\n");
  } else {
    std::string err;
    auto tok = Tokenizer::Load(model, 151936, &err);
    Expect(tok != nullptr, "tokenizer loads: " + err);
    if (tok) {
      std::size_t checked = 0, official = 0;
      for (const auto& c : cases->items()) {
        const auto msgs = Messages(c);
        const std::string id = c.member_str("id");
        const auto ids = Tokenize(*tok, msgs);
        Expect(ids == Ints(c.find("ids")), "token ids, case " + id);
        const json::Value* same = c.find("official_ids_equal");
        if (same != nullptr && same->as_bool()) {
          Expect(ids == Ints(c.find("official_ids")),
                 "token ids equal apply_chat_template's, case " + id);
          ++official;
        }
        const auto pre = PreambleIds(*tok, ModeOf(msgs));
        const json::Value* pfx = c.find("preamble_is_prefix");
        if (pfx != nullptr && pfx->as_bool())
          Expect(ids.size() > pre.size() &&
                     std::equal(pre.begin(), pre.end(), ids.begin()),
                 "the preamble is a prefix of the prompt ids, case " + id);
        ++checked;
      }
      std::printf("token ids: %zu cases checked (%zu also against the official "
                  "apply_chat_template ids)\n",
                  checked, official);
      LabelTokens lt;
      Expect(BuildLabelTokens(*tok, &lt, &err), "label tokens build: " + err);
      const json::Value* want = fixture.find("label_tokens");
      if (want != nullptr) {
        Expect(lt.prefix == Ints(want->find("prefix")),
               "\"Safety:\" ids equal the reference tokenizer's");
        for (std::size_t i = 0; i < 3; ++i)
          Expect(lt.label[i] == Ints(want->find(std::string(kSafetyNames[i]))),
                 "label ids of " + std::string(kSafetyNames[i]));
      }
      std::printf("label tokens: prefix %zu ids, first pieces %d %d %d\n",
                  lt.prefix.size(), lt.first[0], lt.first[1], lt.first[2]);
    }
  }
  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
