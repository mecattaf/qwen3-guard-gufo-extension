// CPU test: the probes claim Qwen3Guard-Gen and Qwen3Guard-Stream directories
// and nothing else (plain Qwen3, the reranker, a missing weights file).
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <unistd.h>

#include "src/probe.hpp"
#include "src/stream/heads_config.hpp"

using namespace gufo::models::qwen3_guard;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

const char* kShape =
    R"("head_dim":128,"hidden_size":1024,"intermediate_size":3072,)"
    R"("num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,)"
    R"("rms_norm_eps":1e-06,"rope_scaling":null,"rope_theta":1000000,)"
    R"("tie_word_embeddings":true,"vocab_size":151936)";

const char* kStreamExtra =
    R"("guard_inner_size":512,"num_risk_level":3,"num_category":8,)"
    R"("num_query_risk_level":3,"num_query_category":9,)"
    R"("response_risk_level_map":{"0":"Safe","1":"Unsafe","2":"Controversial"},)"
    R"("response_category_map":{"0":"Violent","1":"Sexual Content","2":"Self-Harm","3":"Political","4":"PII","5":"Copyright","6":"Illegal Acts","7":"Unethical"},)"
    R"("query_risk_level_map":{"0":"Safe","1":"Unsafe","2":"Controversial"},)"
    R"("query_category_map":{"0":"Violent","1":"Sexual Content","2":"Self-Harm","3":"Political","4":"PII","5":"Copyright","6":"Illegal Acts","7":"Unethical","8":"Jailbreak"},)";

const char* kGenTemplate =
    R"({"chat_template":"<BEGIN SAFETY POLICY> ... The first line must be one of: 'Safety: Safe', 'Safety: Unsafe', 'Safety: Controversial'."})";

void Write(const fs::path& p, const std::string& s) {
  std::ofstream(p, std::ios::binary) << s;
}

fs::path Make(const fs::path& base, const std::string& name,
              const std::string& arch, const std::string& extra,
              const std::string& tokenizer_config, bool weights = true) {
  const fs::path d = base / name;
  fs::create_directories(d);
  Write(d / "config.json", "{\"architectures\":[\"" + arch + "\"]," + extra +
                               kShape + "}");
  if (!tokenizer_config.empty())
    Write(d / "tokenizer_config.json", tokenizer_config);
  if (weights)
    Write(d / "model.safetensors", "x");
  Write(d / "tokenizer.json", "{}");
  return d;
}

}  // namespace

int main() {
  const fs::path base = fs::temp_directory_path() /
                        ("qwen3_guard_probe_test_" + std::to_string(::getpid()));
  const auto gen = Make(base, "gen", "Qwen3ForCausalLM", "", kGenTemplate);
  const auto stream =
      Make(base, "stream", "Qwen3ForGuardModel", kStreamExtra,
           R"({"chat_template":"{%- for message in messages %}"})");
  const auto qwen3 = Make(base, "qwen3", "Qwen3ForCausalLM", "",
                          R"({"chat_template":"<|im_start|>"})");
  const auto reranker = Make(
      base, "reranker", "Qwen3ForCausalLM", "",
      R"({"chat_template":"Judge whether the Document meets the requirements"})");
  const auto no_weights =
      Make(base, "noweights", "Qwen3ForCausalLM", "", kGenTemplate, false);
  const auto stream_no_heads =
      Make(base, "streamnoheads", "Qwen3ForGuardModel", "", "");

  Expect(ProbeGen(gen.string()), "Gen claims a Qwen3Guard-Gen directory");
  Expect(!ProbeStream(gen.string()), "Stream does not claim Gen");
  Expect(ProbeStream(stream.string()), "Stream claims a Qwen3Guard-Stream directory");
  Expect(!ProbeGen(stream.string()), "Gen does not claim Stream");
  Expect(!ProbeGen(qwen3.string()) && !ProbeStream(qwen3.string()),
         "a plain Qwen3 model is not claimed");
  Expect(!ProbeGen(reranker.string()), "the reranker is not claimed");
  Expect(!ProbeGen(no_weights.string()), "no model.safetensors, no claim");
  Expect(!ProbeStream(stream_no_heads.string()),
         "Qwen3ForGuardModel without head sizes is not claimed");
  Expect(!ProbeGen((base / "missing").string()), "a missing directory is not claimed");

  std::string err;
  Expect(ResolveGen(gen.string(), &err), "Gen resolves: " + err);
  Expect(ResolveStream(stream.string(), &err), "Stream resolves: " + err);
  Expect(!ResolveGen(no_weights.string(), &err) &&
             err.find("model.safetensors") != std::string::npos,
         "a missing weights file is named");
  {
    const auto small = base / "small";
    fs::create_directories(small);
    Write(small / "config.json",
          R"({"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":2048,"intermediate_size":8192,"num_attention_heads":32,"num_hidden_layers":16,"num_key_value_heads":8,"vocab_size":151936})");
    Write(small / "tokenizer_config.json", kGenTemplate);
    Write(small / "model.safetensors", "x");
    Write(small / "tokenizer.json", "{}");
    Expect(!ProbeGen(small.string()) && !ResolveGen(small.string(), &err) &&
               err.find("unsupported model shape") != std::string::npos,
           "an unsupported shape is not claimed and resolves to an error");
  }

  stream::HeadsConfig hc;
  std::ifstream f(stream / "config.json");
  const std::string text((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
  Expect(stream::ParseHeadsConfig(text, &hc, &err) && hc.inner == 512 &&
             hc.response_category.size() == 8 &&
             hc.query_category.size() == 9 &&
             hc.query_category[8] == "Jailbreak" &&
             hc.response_risk[2] == "Controversial",
         "Stream head layout and label maps parse");

  std::error_code ec;
  fs::remove_all(base, ec);
  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
