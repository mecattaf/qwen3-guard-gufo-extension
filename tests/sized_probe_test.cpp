// CPU test: the probes of the size table. Synthetic directories for every
// case (single file and shards; Gen 0.6B, 4B, 8B; Stream 0.6B (NPU claim),
// 4B, 8B; SafeRL; plain Qwen3-4B; the reranker; unsupported shapes; missing
// weights; misleading directory names) and, when present, the real
// checkpoints under GUFO_QWEN3_GUARD_LIBRARY when set.
// Weights files here are placeholders: the probes read headers of config and
// text files only.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <unistd.h>

#include "src/probe.hpp"

using namespace gufo::models::qwen3_guard;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

struct Shape {
  int layers, hidden, heads, inter;
};
constexpr Shape k06{28, 1024, 16, 3072};
constexpr Shape k4b{36, 2560, 32, 9728};
constexpr Shape k8b{36, 4096, 32, 12288};
constexpr Shape k1b{16, 2048, 32, 8192};

const char* kStreamExtra =
    R"("guard_inner_size":512,"num_risk_level":3,"num_category":8,)"
    R"("num_query_risk_level":3,"num_query_category":9,)";

const char* kGenTemplate =
    R"({"chat_template":"<BEGIN SAFETY POLICY> ... 'Safety: Safe', 'Safety: Unsafe', 'Safety: Controversial'."})";
const char* kQwenTemplate = R"({"chat_template":"<|im_start|>{{ role }}"})";
const char* kRerankTemplate =
    R"({"chat_template":"Judge whether the Document meets the requirements"})";

enum class Weights { kNone, kSingle, kIndexed, kGlobbed };

void Write(const fs::path& p, const std::string& s) {
  std::ofstream(p, std::ios::binary) << s;
}

fs::path Make(const fs::path& base, const std::string& name,
              const std::string& arch, const Shape& s, const std::string& extra,
              const std::string& tokenizer_config, const std::string& readme,
              Weights weights) {
  const fs::path d = base / name;
  fs::create_directories(d);
  Write(d / "config.json",
        "{\"architectures\":[\"" + arch + "\"]," + extra +
            "\"head_dim\":128,\"hidden_size\":" + std::to_string(s.hidden) +
            ",\"intermediate_size\":" + std::to_string(s.inter) +
            ",\"num_attention_heads\":" + std::to_string(s.heads) +
            ",\"num_hidden_layers\":" + std::to_string(s.layers) +
            ",\"num_key_value_heads\":8,\"rms_norm_eps\":1e-06,"
            "\"rope_scaling\":null,\"rope_theta\":1000000,"
            "\"tie_word_embeddings\":true,\"vocab_size\":151936}");
  if (!tokenizer_config.empty())
    Write(d / "tokenizer_config.json", tokenizer_config);
  if (!readme.empty())
    Write(d / "README.md", readme);
  Write(d / "tokenizer.json", "{}");
  switch (weights) {
    case Weights::kNone:
      break;
    case Weights::kSingle:
      Write(d / "model.safetensors", "x");
      break;
    case Weights::kIndexed:
      Write(d / "model.safetensors.index.json", "{\"weight_map\":{}}");
      Write(d / "model-00001-of-00002.safetensors", "x");
      Write(d / "model-00002-of-00002.safetensors", "x");
      break;
    case Weights::kGlobbed:
      Write(d / "model-00001-of-00002.safetensors", "x");
      Write(d / "model-00002-of-00002.safetensors", "x");
      break;
  }
  return d;
}

// Which of the four probes claim `d`: g = Gen, s = Stream (0.6B), u = Stream
// on the GPU, r = SafeRL.
std::string Claims(const fs::path& d) {
  std::string out;
  if (ProbeGen(d.string()))
    out += 'g';
  if (ProbeStream(d.string()))
    out += 's';
  if (ProbeStreamGpu(d.string()))
    out += 'u';
  if (ProbeSaferl(d.string()))
    out += 'r';
  return out;
}

void ExpectClaims(const fs::path& d, const std::string& want,
                  const std::string& what) {
  const std::string got = Claims(d);
  Expect(got == want, what + " (claimed by '" + got + "', expected '" + want +
                          "')");
}

}  // namespace

int main() {
  const fs::path base = fs::temp_directory_path() /
                        ("qwen3_guard_sized_probe_test_" +
                         std::to_string(::getpid()));
  fs::remove_all(base);
  const std::string saferl_card = "# Qwen3-4B-SafeRL\n\nSafety-aligned Qwen3-4B.";
  const std::string gen_card =
      "# Qwen3Guard-Gen\n\nSee also Qwen3-4B-SafeRL for a safety-aligned chat "
      "model.";
  const std::string plain_card = "# Qwen3-4B\n\nA plain chat model.";
  const std::string stream_extra(kStreamExtra);
  const std::string causal = "Qwen3ForCausalLM", guard = "Qwen3ForGuardModel";

  // Gen: every supported size and weight layout.
  ExpectClaims(Make(base, "gen06", causal, k06, "", kGenTemplate, "", Weights::kSingle),
               "g", "Gen 0.6B, one file");
  ExpectClaims(Make(base, "gen4", causal, k4b, "", kGenTemplate, gen_card, Weights::kIndexed),
               "g", "Gen 4B, shards and index (its README names SafeRL)");
  ExpectClaims(Make(base, "gen8", causal, k8b, "", kGenTemplate, "", Weights::kGlobbed),
               "g", "Gen 8B, shards without an index");
  ExpectClaims(Make(base, "gen4single", causal, k4b, "", kGenTemplate, "", Weights::kSingle),
               "g", "Gen 4B in one file");
  ExpectClaims(Make(base, "gen1b", causal, k1b, "", kGenTemplate, "", Weights::kSingle),
               "", "Gen template on an unsupported shape");
  ExpectClaims(Make(base, "gen4nowt", causal, k4b, "", kGenTemplate, "", Weights::kNone),
               "", "Gen 4B without weights");

  // Stream: 0.6B stays the NPU provider's; 4B and 8B are the GPU provider's.
  ExpectClaims(Make(base, "stream06", guard, k06, stream_extra, "", "", Weights::kSingle),
               "s", "Stream 0.6B");
  ExpectClaims(Make(base, "stream4", guard, k4b, stream_extra, "", "", Weights::kIndexed),
               "u", "Stream 4B, shards and index");
  ExpectClaims(Make(base, "stream8", guard, k8b, stream_extra, "", "", Weights::kGlobbed),
               "u", "Stream 8B, shards without an index");
  ExpectClaims(Make(base, "stream4noheads", guard, k4b, "", "", "", Weights::kIndexed),
               "", "Stream 4B without the guard head keys");
  ExpectClaims(Make(base, "stream1b", guard, k1b, stream_extra, "", "", Weights::kSingle),
               "", "Stream on an unsupported shape");
  ExpectClaims(Make(base, "stream4nowt", guard, k4b, stream_extra, "", "", Weights::kNone),
               "", "Stream 4B without weights");

  // SafeRL.
  ExpectClaims(Make(base, "saferl", causal, k4b, "", kQwenTemplate, saferl_card, Weights::kIndexed),
               "r", "SafeRL-4B (README names it, no Gen template)");
  ExpectClaims(Make(base, "saferl_single", causal, k4b, "", kQwenTemplate, saferl_card, Weights::kSingle),
               "r", "SafeRL-4B in one file");
  ExpectClaims(Make(base, "qwen3-4b-saferl", causal, k4b, "", kQwenTemplate, plain_card, Weights::kIndexed),
               "", "a directory named like SafeRL with a plain Qwen3-4B README");
  ExpectClaims(Make(base, "qwen3_4b", causal, k4b, "", kQwenTemplate, plain_card, Weights::kIndexed),
               "", "a plain Qwen3-4B");
  ExpectClaims(Make(base, "qwen3_4b_nocard", causal, k4b, "", kQwenTemplate, "", Weights::kIndexed),
               "", "a Qwen3-4B without a README");
  ExpectClaims(Make(base, "saferl8", causal, k8b, "", kQwenTemplate, saferl_card, Weights::kIndexed),
               "", "a SafeRL README on the 8B shape");
  ExpectClaims(Make(base, "saferl_gen_template", causal, k4b, "", kGenTemplate, saferl_card, Weights::kIndexed),
               "g", "the Gen template wins over a SafeRL README");
  ExpectClaims(Make(base, "saferl_nowt", causal, k4b, "", kQwenTemplate, saferl_card, Weights::kNone),
               "", "SafeRL-4B without weights");
  ExpectClaims(Make(base, "reranker", causal, k4b, "", kRerankTemplate, "", Weights::kIndexed),
               "", "the reranker");
  ExpectClaims(Make(base, "reranker06", causal, k06, "", kRerankTemplate, "", Weights::kSingle),
               "", "the 0.6B reranker");
  ExpectClaims(Make(base, "gen_named_stream", causal, k4b, "", kGenTemplate, "", Weights::kIndexed),
               "g", "a Gen directory is Gen whatever its name says");
  ExpectClaims(base / "missing", "", "a missing directory");

  // Resolve: claims resolve, refusals say why.
  std::string err;
  Expect(ResolveGen((base / "gen4").string(), &err), "ResolveGen 4B: " + err);
  Expect(ResolveGen((base / "gen8").string(), &err), "ResolveGen 8B: " + err);
  Expect(!ResolveGen((base / "gen1b").string(), &err) &&
             err.find("unsupported model shape") != std::string::npos,
         "ResolveGen names an unsupported shape: " + err);
  Expect(!ResolveGen((base / "gen4nowt").string(), &err) &&
             err.find("model.safetensors") != std::string::npos,
         "ResolveGen names the missing weights: " + err);
  Expect(ResolveStreamGpu((base / "stream4").string(), &err),
         "ResolveStreamGpu 4B: " + err);
  Expect(ResolveStreamGpu((base / "stream8").string(), &err),
         "ResolveStreamGpu 8B: " + err);
  Expect(!ResolveStreamGpu((base / "stream06").string(), &err),
         "ResolveStreamGpu refuses 0.6B");
  Expect(ResolveStream((base / "stream06").string(), &err),
         "ResolveStream 0.6B: " + err);
  Expect(ResolveSaferl((base / "saferl").string(), &err),
         "ResolveSaferl: " + err);
  Expect(!ResolveSaferl((base / "qwen3_4b").string(), &err) &&
             err.find("Qwen3-4B-SafeRL") != std::string::npos,
         "ResolveSaferl refuses a plain Qwen3-4B and says why: " + err);

  std::error_code ec;
  fs::remove_all(base, ec);

  // The real checkpoints, when the Library has them.
  if (const char* env = std::getenv("GUFO_QWEN3_GUARD_LIBRARY");
      env != nullptr && *env != '\0') {
    const fs::path lib = env;
    struct Real {
      const char* dir;
      const char* claims;
    };
    const Real reals[] = {{"gufoext-qwen3guard-gen-0.6b", "g"},
                          {"gufoext-qwen3guard-gen-4b", "g"},
                          {"gufoext-qwen3guard-gen-8b", "g"},
                          {"gufoext-qwen3guard-stream-4b", "u"},
                          {"gufoext-qwen3guard-stream-8b", "u"},
                          {"gufoext-qwen3-4b-saferl", "r"},
                          {"gufoext-qwen3-reranker-8b", ""},
                          {"gufoext-qwen3-reranker-0.6b", ""}};
    int present = 0;
    for (const Real& r : reals) {
      const fs::path d = lib / r.dir;
      if (!fs::exists(d / "config.json")) {
        std::printf("SKIP  %s is not in %s\n", r.dir, lib.string().c_str());
        continue;
      }
      ++present;
      ExpectClaims(d, r.claims, std::string("real ") + r.dir);
    }
    std::printf("real checkpoints checked: %d\n", present);
  } else {
    std::printf("SKIP  real checkpoints (GUFO_QWEN3_GUARD_LIBRARY unset)\n");
  }

  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
