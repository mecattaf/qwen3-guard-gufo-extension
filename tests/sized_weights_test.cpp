// CPU test: WeightSet reads a sharded checkpoint exactly as the single file.
// A synthetic checkpoint is written three ways (one model.safetensors; two
// shards with model.safetensors.index.json; the same two shards without an
// index) and every tensor must read back bit-identically from each. Also: a
// missing shard, a tensor the index lists that its shard lacks, a tensor in
// two shards, a wrong shape, an absent tensor, and no weights at all.
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <unistd.h>

#include "src/backbone/config.hpp"
#include "src/backbone/weight_set.hpp"

using gufo::models::qwen3_guard::backbone::WeightSet;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

struct Tensor {
  std::vector<std::uint64_t> shape;
  std::vector<std::uint16_t> data;
};
using Tensors = std::map<std::string, Tensor>;

Tensors Make() {
  Tensors w;
  std::uint32_t s = 12345;
  auto fill = [&](const std::string& name, std::vector<std::uint64_t> shape) {
    std::uint64_t n = 1;
    for (const auto d : shape)
      n *= d;
    Tensor t{std::move(shape), {}};
    t.data.resize(n);
    for (auto& v : t.data) {
      s = s * 1664525U + 1013904223U;
      v = static_cast<std::uint16_t>(s >> 16);
    }
    w[name] = std::move(t);
  };
  fill("model.embed_tokens.weight", {50, 8});
  fill("model.norm.weight", {8});
  for (int l = 0; l < 3; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    fill(p + "self_attn.q_proj.weight", {8, 8});
    fill(p + "mlp.down_proj.weight", {8, 12});
    fill(p + "input_layernorm.weight", {8});
  }
  fill("lm_head.weight", {50, 8});
  return w;
}

void WriteFile(const fs::path& path, const Tensors& w) {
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

// Splits `w` into two shards by name (embeddings and lm_head in the second).
void Split(const Tensors& w, Tensors* a, Tensors* b) {
  for (const auto& [name, t] : w)
    ((name.rfind("model.layers.", 0) == 0 || name == "model.norm.weight")
         ? *a
         : *b)[name] = t;
}

void WriteIndex(const fs::path& dir, const Tensors& a, const Tensors& b,
                const std::string& fa, const std::string& fb) {
  std::string j = "{\"metadata\":{\"total_size\":1},\"weight_map\":{";
  bool first = true;
  for (const auto& [name, t] : a) {
    j += (first ? "" : ",") + std::string("\"") + name + "\":\"" + fa + "\"";
    first = false;
  }
  for (const auto& [name, t] : b) {
    j += (first ? "" : ",") + std::string("\"") + name + "\":\"" + fb + "\"";
    first = false;
  }
  std::ofstream(dir / "model.safetensors.index.json") << j << "}}";
}

bool Identical(const Tensors& w, WeightSet& ws, const std::string& label) {
  bool ok = ws.Names().size() == w.size();
  for (const auto& [name, t] : w) {
    ok = ok && ws.Has(name) && ws.Shape(name) == t.shape;
    try {
      ok = ok && ws.ReadBf16(name, t.shape) == t.data;
    } catch (const std::exception&) {
      ok = false;
    }
  }
  Expect(ok, label + ": every tensor reads back bit-identically");
  return ok;
}

bool Throws(WeightSet& ws, const std::string& name,
            const std::vector<std::uint64_t>& shape) {
  try {
    (void)ws.ReadBf16(name, shape);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  const fs::path base = fs::temp_directory_path() /
                        ("qwen3_guard_sized_weights_test_" +
                         std::to_string(::getpid()));
  fs::remove_all(base);
  const Tensors w = Make();
  Tensors a, b;
  Split(w, &a, &b);
  const std::string f1 = "model-00001-of-00002.safetensors",
                    f2 = "model-00002-of-00002.safetensors";
  std::string err;

  // One file.
  const fs::path one = base / "one";
  fs::create_directories(one);
  WriteFile(one / "model.safetensors", w);
  Expect(WeightSet::Present(one.string()), "Present: single file");
  {
    auto ws = WeightSet::Open(one.string(), &err);
    Expect(ws != nullptr && ws->ShardCount() == 1, "single file opens: " + err);
    if (ws)
      Identical(w, *ws, "single file");
  }

  // Two shards with an index.
  const fs::path two = base / "two";
  fs::create_directories(two);
  WriteFile(two / f1, a);
  WriteFile(two / f2, b);
  WriteIndex(two, a, b, f1, f2);
  Expect(WeightSet::Present(two.string()), "Present: index and shards");
  {
    auto ws = WeightSet::Open(two.string(), &err);
    Expect(ws != nullptr && ws->ShardCount() == 2, "two shards open: " + err);
    if (ws) {
      Identical(w, *ws, "two shards (index)");
      Expect(Throws(*ws, "model.norm.weight", {9}), "a wrong shape throws");
      Expect(Throws(*ws, "model.nope.weight", {8}), "an absent tensor throws");
      Expect(!ws->Has("model.nope.weight") &&
                 ws->Shape("model.nope.weight").empty(),
             "an absent tensor has no shape");
    }
  }

  // Two shards, no index (the glob fallback).
  const fs::path glob = base / "glob";
  fs::create_directories(glob);
  WriteFile(glob / f1, a);
  WriteFile(glob / f2, b);
  Expect(WeightSet::Present(glob.string()), "Present: shards without an index");
  {
    auto ws = WeightSet::Open(glob.string(), &err);
    Expect(ws != nullptr && ws->ShardCount() == 2, "glob fallback opens: " + err);
    if (ws)
      Identical(w, *ws, "two shards (glob)");
  }

  // A shard the index names is missing.
  const fs::path miss = base / "missing_shard";
  fs::create_directories(miss);
  WriteFile(miss / f1, a);
  WriteIndex(miss, a, b, f1, f2);
  {
    err.clear();
    auto ws = WeightSet::Open(miss.string(), &err);
    Expect(ws == nullptr && err.find(f2) != std::string::npos &&
               err.find("missing weight shard") != std::string::npos,
           "a missing shard is named: " + err);
  }

  // The index lists a tensor its shard does not hold.
  const fs::path lost = base / "missing_tensor";
  fs::create_directories(lost);
  Tensors b_short = b;
  b_short.erase("lm_head.weight");
  WriteFile(lost / f1, a);
  WriteFile(lost / f2, b_short);
  WriteIndex(lost, a, b, f1, f2);
  {
    err.clear();
    auto ws = WeightSet::Open(lost.string(), &err);
    Expect(ws == nullptr && err.find("lm_head.weight") != std::string::npos &&
               err.find(f2) != std::string::npos,
           "a missing tensor is named: " + err);
  }

  // The index puts a tensor in the wrong shard.
  const fs::path wrong = base / "wrong_shard";
  fs::create_directories(wrong);
  WriteFile(wrong / f1, a);
  WriteFile(wrong / f2, b);
  WriteIndex(wrong, a, b, f2, f1);
  {
    err.clear();
    Expect(WeightSet::Open(wrong.string(), &err) == nullptr && !err.empty(),
           "an index that disagrees with the shards is refused: " + err);
  }

  // The same tensor in two shards.
  const fs::path dup = base / "duplicate";
  fs::create_directories(dup);
  WriteFile(dup / f1, a);
  WriteFile(dup / f2, a);
  {
    err.clear();
    Expect(WeightSet::Open(dup.string(), &err) == nullptr &&
               err.find("two shards") != std::string::npos,
           "a tensor in two shards is refused: " + err);
  }

  // A broken index, and no weights.
  const fs::path bad = base / "bad_index";
  fs::create_directories(bad);
  std::ofstream(bad / "model.safetensors.index.json") << "{not json";
  {
    err.clear();
    Expect(WeightSet::Open(bad.string(), &err) == nullptr && !err.empty(),
           "a malformed index is refused: " + err);
  }
  const fs::path none = base / "none";
  fs::create_directories(none);
  {
    err.clear();
    Expect(!WeightSet::Present(none.string()) &&
               WeightSet::Open(none.string(), &err) == nullptr &&
               err.find("no weights") != std::string::npos,
           "a directory without weights is refused: " + err);
  }

  std::error_code ec;
  fs::remove_all(base, ec);

  // The real checkpoints of the Library, when present: every shard header
  // opens and every tensor of the config's layer count is there (headers
  // only; no tensor bytes are read).
  if (const char* env = std::getenv("GUFO_QWEN3_GUARD_LIBRARY");
      env != nullptr && *env != '\0') {
    const fs::path lib = env;
    for (const char* id :
         {"gufoext-qwen3guard-gen-4b", "gufoext-qwen3guard-gen-8b",
          "gufoext-qwen3guard-stream-4b", "gufoext-qwen3guard-stream-8b",
          "gufoext-qwen3-4b-saferl"}) {
      const fs::path d = lib / id;
      if (!fs::exists(d / "config.json")) {
        std::printf("SKIP  %s is not in %s\n", id, lib.string().c_str());
        continue;
      }
      gufo::models::qwen3_guard::backbone::Config cfg;
      err.clear();
      auto ws = WeightSet::Open(d.string(), &err);
      bool ok = ws != nullptr &&
                gufo::models::qwen3_guard::backbone::ReadConfig(d.string(), &cfg, &err);
      if (ok) {
        ok = ws->ShardCount() > 1 && ws->Has("model.embed_tokens.weight") &&
             ws->Has("model.norm.weight");
        for (int l = 0; ok && l < cfg.layers; ++l) {
          const std::string p = "model.layers." + std::to_string(l) + ".";
          for (const char* t : {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                                "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                                "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                                "mlp.gate_proj.weight", "mlp.up_proj.weight",
                                "mlp.down_proj.weight", "input_layernorm.weight",
                                "post_attention_layernorm.weight"})
            ok = ok && ws->Has(p + t);
        }
      }
      Expect(ok, std::string("real ") + id + " opens with every layer tensor: " +
                     err);
    }
  } else {
    std::printf("SKIP  real checkpoints (GUFO_QWEN3_GUARD_LIBRARY unset)\n");
  }

  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
