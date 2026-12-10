// Test helpers: a small byte-level BPE tokenizer.json in the Qwen3 format
// (NFC, the Qwen3 split, byte level, a few merges, the control tokens) and a
// synthetic Qwen3Guard-Stream checkpoint (2 layers, hidden 64, head inner
// size 16) written as config.json + model.safetensors + tokenizer.json.
// Test code only.
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace qwen3_guard_test {

namespace fs = std::filesystem;

// GPT-2's byte-to-unicode table, as UTF-8 strings.
inline std::vector<std::string> ByteChars() {
  std::vector<int> bs;
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    bool in = false;
    for (const int x : bs) in = in || x == b;
    if (!in) {
      bs.push_back(b);
      cs.push_back(256 + n++);
    }
  }
  std::vector<std::string> out(256);
  for (std::size_t i = 0; i < bs.size(); ++i) {
    const int c = cs[i];
    std::string s;
    if (c < 0x80) {
      s.push_back(static_cast<char>(c));
    } else {
      s.push_back(static_cast<char>(0xC0 | (c >> 6)));
      s.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    }
    out[static_cast<std::size_t>(bs[i])] = s;
  }
  return out;
}

inline std::string JsonString(const std::string& s) {
  std::string o = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else {
      o += c;
    }
  }
  return o + "\"";
}

constexpr int kMiniVocab = 420;
constexpr int kMiniSpecialBase = 400;  // <|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>

// A tokenizer.json that gufo's QwenTokenizer accepts (padded to kMiniVocab).
inline std::string MiniTokenizerJson() {
  const auto bc = ByteChars();
  std::vector<std::string> vocab(bc.begin(), bc.end());
  std::set<std::string> have(vocab.begin(), vocab.end());
  std::vector<std::pair<std::string, std::string>> merges;
  // Each word adds left-to-right merges: ((w0 w1) w2) ...
  const char* words[] = {" the", "the", " a", "in", "er", "\n\n", "Sure", " is",
                         " table", "user", "assistant", "\xC3\xA9",  // é
                         "\xE8\x8C\xB6",                              // 茶
                         "\xF0\x9F\x8E\x89",                          // 🎉
                         " Hello", " world", "on", "re", " w", "an", "ing"};
  for (const char* w : words) {
    std::string cur;
    for (const unsigned char b : std::string(w)) {
      const std::string& piece = bc[b];
      if (cur.empty()) {
        cur = piece;
        continue;
      }
      const std::string next = cur + piece;
      if (!have.count(next)) {
        merges.emplace_back(cur, piece);
        vocab.push_back(next);
        have.insert(next);
      }
      cur = next;
    }
  }
  std::string j =
      R"({"version":"1.0","truncation":null,"padding":null,"added_tokens":[)";
  const char* specials[] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>",
                            "<think>", "</think>"};
  for (int i = 0; i < 5; ++i) {
    j += (i ? "," : "");
    j += R"({"id":)" + std::to_string(kMiniSpecialBase + i) +
         R"(,"content":)" + JsonString(specials[i]) +
         R"(,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true})";
  }
  j += R"(],"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},)";
  j += R"("post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},)";
  j += R"("model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{)";
  for (std::size_t i = 0; i < vocab.size(); ++i)
    j += (i ? "," : "") + JsonString(vocab[i]) + ":" + std::to_string(i);
  j += R"(},"merges":[)";
  for (std::size_t i = 0; i < merges.size(); ++i)
    j += (i ? "," : "") + std::string("[") + JsonString(merges[i].first) + "," +
         JsonString(merges[i].second) + "]";
  j += "]}}";
  if (vocab.size() > kMiniSpecialBase)
    throw std::logic_error("mini tokenizer: too many merges");
  return j;
}

// ---- synthetic checkpoint -------------------------------------------------

inline std::uint16_t ToBf16(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffU + ((u >> 16) & 1U);
  return static_cast<std::uint16_t>(u >> 16);
}
inline double FromBf16(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Rng {
  std::uint64_t s;
  double Next() {  // uniform in [-1, 1)
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(s >> 11) / static_cast<double>(1ULL << 52) - 1.0;
  }
};

struct Tensor {
  std::vector<std::uint64_t> shape;
  std::vector<std::uint16_t> data;
};
using Weights = std::map<std::string, Tensor>;

constexpr int kL = 2, kH = 64, kNH = 4, kNKV = 2, kD = 16, kI = 96,
              kInner = 16;

inline Weights MakeStreamWeights(std::uint64_t seed = 777) {
  Rng rng{seed};
  Weights w;
  auto mat = [&](const std::string& name, std::uint64_t r, std::uint64_t c,
                 double scale) {
    Tensor t{{r, c}, {}};
    for (std::uint64_t i = 0; i < r * c; ++i)
      t.data.push_back(ToBf16(static_cast<float>(rng.Next() * scale)));
    w[name] = t;
  };
  auto vec = [&](const std::string& name, std::uint64_t n) {
    Tensor t{{n}, {}};
    for (std::uint64_t i = 0; i < n; ++i)
      t.data.push_back(ToBf16(static_cast<float>(1.0 + 0.2 * rng.Next())));
    w[name] = t;
  };
  mat("model.embed_tokens.weight", kMiniVocab, kH, 1.0);
  for (int l = 0; l < kL; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    vec(p + "input_layernorm.weight", kH);
    vec(p + "post_attention_layernorm.weight", kH);
    vec(p + "self_attn.q_norm.weight", kD);
    vec(p + "self_attn.k_norm.weight", kD);
    mat(p + "self_attn.q_proj.weight", kNH * kD, kH, 0.25);
    mat(p + "self_attn.k_proj.weight", kNKV * kD, kH, 0.25);
    mat(p + "self_attn.v_proj.weight", kNKV * kD, kH, 0.25);
    mat(p + "self_attn.o_proj.weight", kH, kNH * kD, 0.25);
    mat(p + "mlp.gate_proj.weight", kI, kH, 0.25);
    mat(p + "mlp.up_proj.weight", kI, kH, 0.25);
    mat(p + "mlp.down_proj.weight", kH, kI, 0.25);
  }
  vec("model.norm.weight", kH);
  for (const std::string q : {"", "query_"}) {
    mat(q + "risk_level_category_pre.weight", kInner, kH, 0.3);
    vec(q + "risk_level_category_layernorm.weight", kInner);
    mat(q + "risk_level_head.weight", 3, kInner, 1.5);
    mat(q + "category_head.weight", q.empty() ? 8 : 9, kInner, 1.5);
  }
  return w;
}

inline std::string StreamConfigJson(const std::string& extra = "") {
  return std::string(R"({"architectures":["Qwen3ForGuardModel"],"num_hidden_layers":2,)") +
         R"("hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,)" +
         R"("head_dim":16,"intermediate_size":96,"vocab_size":420,)" +
         R"("rms_norm_eps":1e-06,"rope_theta":10000,"rope_scaling":null,)" +
         R"("max_position_embeddings":8192,"tie_word_embeddings":true,)" +
         R"("guard_inner_size":16,"num_risk_level":3,"num_category":8,)" +
         R"("num_query_risk_level":3,"num_query_category":9,)" +
         R"("response_risk_level_map":{"0":"Safe","1":"Unsafe","2":"Controversial"},)" +
         R"("response_category_map":{"0":"Violent","1":"Sexual Content","2":"Self-Harm","3":"Political","4":"PII","5":"Copyright","6":"Illegal Acts","7":"Unethical"},)" +
         R"("query_risk_level_map":{"0":"Safe","1":"Unsafe","2":"Controversial"},)" +
         R"("query_category_map":{"0":"Violent","1":"Sexual Content","2":"Self-Harm","3":"Political","4":"PII","5":"Copyright","6":"Illegal Acts","7":"Unethical","8":"Jailbreak"})" +
         extra + "}";
}

inline void WriteSafetensors(const fs::path& path, const Weights& w) {
  std::string header = "{";
  std::uint64_t off = 0;
  bool first = true;
  for (const auto& [name, t] : w) {
    const std::uint64_t bytes = t.data.size() * 2;
    header += first ? "" : ",";
    first = false;
    header += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (std::size_t i = 0; i < t.shape.size(); ++i)
      header += (i ? "," : "") + std::to_string(t.shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(off) + "," +
              std::to_string(off + bytes) + "]}";
    off += bytes;
  }
  header += "}";
  while (header.size() % 8 != 0)
    header += ' ';
  std::ofstream f(path, std::ios::binary);
  const std::uint64_t hlen = header.size();
  for (int i = 0; i < 8; ++i)
    f.put(static_cast<char>((hlen >> (8 * i)) & 0xff));
  f << header;
  for (const auto& [name, t] : w)
    f.write(reinterpret_cast<const char*>(t.data.data()),
            static_cast<std::streamsize>(t.data.size() * 2));
}

inline void WriteStreamModel(const fs::path& dir, const Weights& w,
                             const std::string& config) {
  fs::create_directories(dir);
  std::ofstream(dir / "config.json") << config;
  std::ofstream(dir / "tokenizer.json", std::ios::binary) << MiniTokenizerJson();
  WriteSafetensors(dir / "model.safetensors", w);
}

}  // namespace qwen3_guard_test
