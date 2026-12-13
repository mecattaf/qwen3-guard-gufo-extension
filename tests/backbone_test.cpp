// CPU test of the backbone on a small synthetic Qwen3 model (2 layers,
// hidden 64, 4/2 heads of 16, intermediate 96, vocab 50) written to a
// temporary directory as config.json + model.safetensors:
//   - the CPU backend against a plain double-precision implementation of the
//     Qwen3 layer written here, independently of src/backbone;
//   - exactness: one prefill, a split prefill, token-by-token decoding, a
//     prefix-cache start, other thread counts and a sequence over one chunk
//     all give the same bits;
//   - state semantics (clone, truncate, capacity, cancellation), the logits
//     subset, the output-head choice, config validation.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include "src/backbone/backbone.hpp"
#include "src/backbone/config.hpp"
#include "src/backbone/prefix_cache.hpp"

namespace bb = gufo::models::qwen3_guard::backbone;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

constexpr int kL = 2, kH = 64, kNH = 4, kNKV = 2, kD = 16, kI = 96, kV = 50;
constexpr double kTheta = 10000.0, kEps = 1e-6;

std::uint16_t ToBf16(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffU + ((u >> 16) & 1U);  // round to nearest even
  return static_cast<std::uint16_t>(u >> 16);
}
double FromBf16(std::uint16_t b) {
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

std::map<std::string, Tensor> MakeWeights(bool with_lm_head,
                                          bool lm_head_same) {
  Rng rng{12345};
  std::map<std::string, Tensor> w;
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
  mat("model.embed_tokens.weight", kV, kH, 1.0);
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
  if (with_lm_head) {
    if (lm_head_same)
      w["lm_head.weight"] = w["model.embed_tokens.weight"];
    else
      mat("lm_head.weight", kV, kH, 1.0);
  }
  return w;
}

void WriteModel(const fs::path& dir, const std::map<std::string, Tensor>& w,
                const std::string& extra_config = "") {
  fs::create_directories(dir);
  std::ofstream(dir / "config.json")
      << R"({"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":2,)"
      << R"("hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,)"
      << R"("head_dim":16,"intermediate_size":96,"vocab_size":50,)"
      << R"("rms_norm_eps":1e-06,"rope_theta":10000,"rope_scaling":null,)"
      << R"("max_position_embeddings":4096,"tie_word_embeddings":true)"
      << extra_config << "}";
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
  std::ofstream f(dir / "model.safetensors", std::ios::binary);
  const std::uint64_t hlen = header.size();
  for (int i = 0; i < 8; ++i)
    f.put(static_cast<char>((hlen >> (8 * i)) & 0xff));
  f << header;
  for (const auto& [name, t] : w)
    f.write(reinterpret_cast<const char*>(t.data.data()),
            static_cast<std::streamsize>(t.data.size() * 2));
}

// ---- Independent double-precision Qwen3 forward ----------------------------
struct Ref {
  const std::map<std::string, Tensor>& w;
  double W(const std::string& n, std::size_t i) const {
    return FromBf16(w.at(n).data[i]);
  }
  void RmsNorm(std::vector<double>& x, const std::string& n, std::size_t off,
               std::size_t len) const {
    double ss = 0;
    for (std::size_t i = 0; i < len; ++i)
      ss += x[off + i] * x[off + i];
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(len) + kEps);
    for (std::size_t i = 0; i < len; ++i)
      x[off + i] = x[off + i] * inv * W(n, i);
  }
  std::vector<double> Linear(const std::vector<double>& x, const std::string& n,
                             int out, int in) const {
    std::vector<double> y(static_cast<std::size_t>(out), 0.0);
    for (int o = 0; o < out; ++o)
      for (int i = 0; i < in; ++i)
        y[static_cast<std::size_t>(o)] +=
            W(n, static_cast<std::size_t>(o * in + i)) *
            x[static_cast<std::size_t>(i)];
    return y;
  }
  void Rope(std::vector<double>& v, std::size_t off, int pos) const {
    for (int i = 0; i < kD / 2; ++i) {
      const double inv = 1.0 / std::pow(kTheta, (2.0 * i) / kD);
      const double a = pos * inv;
      const double x0 = v[off + static_cast<std::size_t>(i)],
                   x1 = v[off + static_cast<std::size_t>(i + kD / 2)];
      v[off + static_cast<std::size_t>(i)] = x0 * std::cos(a) - x1 * std::sin(a);
      v[off + static_cast<std::size_t>(i + kD / 2)] =
          x1 * std::cos(a) + x0 * std::sin(a);
    }
  }
  // Final-norm hidden rows of every position.
  std::vector<std::vector<double>> Forward(const std::vector<int>& ids) const {
    const std::size_t T = ids.size();
    std::vector<std::vector<double>> x(T, std::vector<double>(kH));
    for (std::size_t t = 0; t < T; ++t)
      for (int i = 0; i < kH; ++i)
        x[t][static_cast<std::size_t>(i)] =
            W("model.embed_tokens.weight",
              static_cast<std::size_t>(ids[t] * kH + i));
    for (int l = 0; l < kL; ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      std::vector<std::vector<double>> q(T), k(T), v(T);
      for (std::size_t t = 0; t < T; ++t) {
        std::vector<double> xn = x[t];
        RmsNorm(xn, p + "input_layernorm.weight", 0, kH);
        q[t] = Linear(xn, p + "self_attn.q_proj.weight", kNH * kD, kH);
        k[t] = Linear(xn, p + "self_attn.k_proj.weight", kNKV * kD, kH);
        v[t] = Linear(xn, p + "self_attn.v_proj.weight", kNKV * kD, kH);
        for (int h = 0; h < kNH; ++h) {
          RmsNorm(q[t], p + "self_attn.q_norm.weight",
                  static_cast<std::size_t>(h * kD), kD);
          Rope(q[t], static_cast<std::size_t>(h * kD), static_cast<int>(t));
        }
        for (int h = 0; h < kNKV; ++h) {
          RmsNorm(k[t], p + "self_attn.k_norm.weight",
                  static_cast<std::size_t>(h * kD), kD);
          Rope(k[t], static_cast<std::size_t>(h * kD), static_cast<int>(t));
        }
      }
      for (std::size_t t = 0; t < T; ++t) {
        std::vector<double> ctx(static_cast<std::size_t>(kNH * kD), 0.0);
        for (int h = 0; h < kNH; ++h) {
          const int kvh = h / (kNH / kNKV);
          std::vector<double> s(t + 1);
          double mx = -1e300;
          for (std::size_t u = 0; u <= t; ++u) {
            double d = 0;
            for (int i = 0; i < kD; ++i)
              d += q[t][static_cast<std::size_t>(h * kD + i)] *
                   k[u][static_cast<std::size_t>(kvh * kD + i)];
            s[u] = d / std::sqrt(static_cast<double>(kD));
            mx = std::max(mx, s[u]);
          }
          double sum = 0;
          for (auto& e : s) {
            e = std::exp(e - mx);
            sum += e;
          }
          for (std::size_t u = 0; u <= t; ++u)
            for (int i = 0; i < kD; ++i)
              ctx[static_cast<std::size_t>(h * kD + i)] +=
                  s[u] / sum * v[u][static_cast<std::size_t>(kvh * kD + i)];
        }
        const auto o = Linear(ctx, p + "self_attn.o_proj.weight", kH, kNH * kD);
        for (int i = 0; i < kH; ++i)
          x[t][static_cast<std::size_t>(i)] += o[static_cast<std::size_t>(i)];
      }
      for (std::size_t t = 0; t < T; ++t) {
        std::vector<double> xn = x[t];
        RmsNorm(xn, p + "post_attention_layernorm.weight", 0, kH);
        const auto g = Linear(xn, p + "mlp.gate_proj.weight", kI, kH);
        const auto u = Linear(xn, p + "mlp.up_proj.weight", kI, kH);
        std::vector<double> a(static_cast<std::size_t>(kI));
        for (int i = 0; i < kI; ++i) {
          const double gi = g[static_cast<std::size_t>(i)];
          a[static_cast<std::size_t>(i)] =
              gi / (1.0 + std::exp(-gi)) * u[static_cast<std::size_t>(i)];
        }
        const auto d = Linear(a, p + "mlp.down_proj.weight", kH, kI);
        for (int i = 0; i < kH; ++i)
          x[t][static_cast<std::size_t>(i)] += d[static_cast<std::size_t>(i)];
      }
    }
    for (auto& row : x)
      RmsNorm(row, "model.norm.weight", 0, kH);
    return x;
  }
};

std::vector<std::int32_t> Ids(int n, std::uint64_t seed) {
  Rng r{seed};
  std::vector<std::int32_t> ids;
  for (int i = 0; i < n; ++i)
    ids.push_back(static_cast<std::int32_t>((r.Next() + 1.0) * 0.5 * kV) % kV);
  return ids;
}

std::vector<int> AllRows(int n) {
  std::vector<int> r(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i)
    r[static_cast<std::size_t>(i)] = i;
  return r;
}

std::unique_ptr<bb::Backbone> Load(const fs::path& dir, int threads,
                                   bool prefer_stored = false) {
  bb::BackboneOptions o;
  o.threads = threads;
  o.prefer_stored_lm_head = prefer_stored;
  std::string err;
  auto b = bb::CreateBackbone(dir.string(), o, &err);
  if (!b)
    std::printf("load failed: %s\n", err.c_str());
  return b;
}

std::vector<float> Prefill(bb::Backbone& b, const std::vector<std::int32_t>& ids) {
  auto s = b.NewState(static_cast<int>(ids.size()));
  std::vector<float> h(ids.size() * kH);
  const auto keep = AllRows(static_cast<int>(ids.size()));
  b.Forward(*s, ids, keep, h.data());
  return h;
}

}  // namespace

int main() {
  const fs::path root =
      fs::temp_directory_path() /
      ("qwen3_guard_backbone_test_" + std::to_string(::getpid()));
  const auto weights = MakeWeights(true, true);
  WriteModel(root / "tied", weights);
  WriteModel(root / "untied", MakeWeights(true, false));

  auto b = Load(root / "tied", 4);
  Expect(b != nullptr, "synthetic model loads on the cpu backend");
  if (!b)
    return 1;
  Expect(b->Describe().find("identical") != std::string::npos,
         "tied embedding used; stored identical lm_head detected");

  // 1. Against the independent double-precision forward.
  const auto ids = Ids(40, 7);
  const auto h = Prefill(*b, ids);
  Ref ref{weights};
  const auto want = ref.Forward(std::vector<int>(ids.begin(), ids.end()));
  double worst = 0;
  for (std::size_t t = 0; t < ids.size(); ++t)
    for (int i = 0; i < kH; ++i)
      worst = std::max(worst, std::fabs(h[t * kH + static_cast<std::size_t>(i)] -
                                        want[t][static_cast<std::size_t>(i)]));
  std::printf("      max |cpu - double reference| over 40 rows: %.3g\n", worst);
  Expect(worst < 1e-4, "hidden rows match the double-precision reference");

  // 2. Exactness under splitting.
  {
    auto s = b->NewState(40);
    std::vector<float> split(ids.size() * kH);
    const std::vector<std::int32_t> a(ids.begin(), ids.begin() + 13),
        c(ids.begin() + 13, ids.end());
    b->Forward(*s, a, AllRows(13), split.data());
    b->Forward(*s, c, AllRows(27), split.data() + 13 * kH);
    Expect(split == h, "split prefill (13 + 27) gives identical bits");
    auto d = b->NewState(40);
    std::vector<float> dec(ids.size() * kH);
    const int k0 = 0;
    for (std::size_t t = 0; t < ids.size(); ++t)
      b->Forward(*d, std::span<const std::int32_t>(&ids[t], 1),
                 std::span<const int>(&k0, 1), dec.data() + t * kH);
    Expect(dec == h, "token-by-token decoding gives identical bits");
  }
  {
    auto b1 = Load(root / "tied", 1);
    auto b7 = Load(root / "tied", 7);
    Expect(b1 && Prefill(*b1, ids) == h, "1 thread gives identical bits");
    Expect(b7 && Prefill(*b7, ids) == h, "7 threads give identical bits");
  }
  {
    // Over one 256-row chunk: rows past the boundary match a split run.
    const auto long_ids = Ids(300, 11);
    const auto full = Prefill(*b, long_ids);
    auto s = b->NewState(300);
    std::vector<float> part(300 * kH);
    const std::vector<std::int32_t> a(long_ids.begin(), long_ids.begin() + 100),
        c(long_ids.begin() + 100, long_ids.end());
    b->Forward(*s, a, AllRows(100), part.data());
    b->Forward(*s, c, AllRows(200), part.data() + 100 * kH);
    Expect(part == full, "a 300-row sequence across the chunk boundary is exact");
    // Kept rows only (last-layer trim) equal the same rows of a full keep.
    auto s2 = b->NewState(300);
    const std::vector<int> keep = {0, 255, 256, 299};
    std::vector<float> some(keep.size() * kH);
    b->Forward(*s2, long_ids, keep, some.data());
    bool same = true;
    for (std::size_t i = 0; i < keep.size(); ++i)
      same = same && std::equal(some.begin() + static_cast<long>(i * kH),
                                some.begin() + static_cast<long>((i + 1) * kH),
                                full.begin() + static_cast<long>(static_cast<std::size_t>(keep[i]) * kH));
    Expect(same, "kept rows equal the same rows of a full forward");
  }

  // 3. Prefix cache and state semantics.
  {
    bb::PrefixCache cache(*b);
    const std::vector<std::int32_t> pre(ids.begin(), ids.begin() + 20);
    cache.Add(pre);
    auto start = cache.Begin(ids, 39, 64);
    Expect(start.reused == 20, "prefix cache reuses the 20 shared tokens");
    std::vector<float> rest(20 * kH);
    const std::vector<std::int32_t> tail(ids.begin() + 20, ids.end());
    b->Forward(*start.state, tail, AllRows(20), rest.data());
    Expect(std::equal(rest.begin(), rest.end(), h.begin() + 20 * kH),
           "rows after a cached prefix give identical bits");
    const auto other = Ids(10, 99);
    int lcp = 0;
    while (lcp < 9 && other[static_cast<std::size_t>(lcp)] ==
                          pre[static_cast<std::size_t>(lcp)])
      ++lcp;
    auto miss = cache.Begin(other, 9, 16);
    Expect(miss.reused == lcp, "reuse stops at the first differing token");
    auto capped = cache.Begin(ids, 5, 64);
    Expect(capped.reused == 5, "reuse is capped by max_reuse");
  }
  {
    auto s = b->NewState(8);
    bool threw = false;
    try {
      const auto nine = Ids(9, 3);
      b->Forward(*s, nine, {}, nullptr);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Expect(threw && s->length() == 0, "capacity overflow throws, state unchanged");
    const auto five = Ids(5, 3);
    b->Forward(*s, five, {}, nullptr);
    int polls = 0;
    const bool ok = b->Forward(*s, Ids(2, 4), {}, nullptr,
                               [&] { return ++polls > 1; });
    Expect(!ok && s->length() == 5, "cancellation returns false, length kept");
    auto c = b->Clone(*s, 3, 8);
    Expect(c->length() == 3 && c->capacity() == 8, "clone keeps the first 3");
    b->Truncate(*s, 2);
    Expect(s->length() == 2, "truncate drops positions");
    bool bad_id = false;
    try {
      const std::vector<std::int32_t> oob = {kV};
      b->Forward(*s, oob, {}, nullptr);
    } catch (const std::invalid_argument&) {
      bad_id = true;
    }
    Expect(bad_id, "an out-of-range token id throws");
  }

  // 4. Logits: the subset equals the full rows; the output head choice.
  {
    std::vector<float> full(2 * kV), sub(2 * 3);
    const float* last2 = h.data() + 38 * kH;
    b->Logits(last2, 2, {}, full.data());
    const std::vector<std::int32_t> pick = {3, 17, 49};
    b->Logits(last2, 2, pick, sub.data());
    bool ok = true;
    for (int r = 0; r < 2; ++r)
      for (int j = 0; j < 3; ++j)
        ok = ok && sub[static_cast<std::size_t>(r * 3 + j)] ==
                       full[static_cast<std::size_t>(r * kV + pick[static_cast<std::size_t>(j)])];
    Expect(ok, "logits over a vocabulary subset equal the full rows");
    double worst_logit = 0;
    for (int j = 0; j < kV; ++j) {
      double d = 0;
      for (int i = 0; i < kH; ++i)
        d += want[39][static_cast<std::size_t>(i)] *
             FromBf16(weights.at("model.embed_tokens.weight")
                          .data[static_cast<std::size_t>(j * kH + i)]);
      worst_logit = std::max(worst_logit, std::fabs(d - full[static_cast<std::size_t>(kV + j)]));
    }
    Expect(worst_logit < 1e-3, "logits match the double reference (tied head)");
  }
  {
    auto u = Load(root / "untied", 2);
    Expect(u && u->Describe().find("differs") != std::string::npos,
           "a differing stored lm_head is reported and the embedding used");
    auto p = Load(root / "untied", 2, true);
    if (!u || !p)
      return 1;
    std::vector<float> lu(kV), lp(kV);
    const auto hu = Prefill(*u, ids);
    u->Logits(hu.data() + 39 * kH, 1, {}, lu.data());
    p->Logits(hu.data() + 39 * kH, 1, {}, lp.data());
    Expect(lu != lp, "prefer_stored_lm_head switches the projection");
  }

  // 5. Config validation.
  {
    bb::Config c;
    std::string err;
    Expect(!bb::ParseConfig(R"({"num_hidden_layers":2,"hidden_size":64,
      "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
      "intermediate_size":96,"vocab_size":50,"rope_scaling":{"type":"yarn"}})",
                            &c, &err),
           "rope_scaling is rejected");
    Expect(!bb::ParseConfig(R"({"num_hidden_layers":2,"hidden_size":64,
      "num_attention_heads":4,"num_key_value_heads":3,"head_dim":16,
      "intermediate_size":96,"vocab_size":50})",
                            &c, &err),
           "heads not a multiple of kv heads is rejected");
    bb::Backend be;
    Expect(bb::ParseBackend("cpu", &be) && be == bb::Backend::kCpu &&
               !bb::ParseBackend("gpu", &be),
           "backend names parse");
    bb::BackboneOptions o;
    o.backend = bb::Backend::kNpu;
    std::string why;
    Expect(!bb::CreateBackbone((root / "tied").string(), o, &why) &&
               why.find("not part of this build") != std::string::npos,
           "the npu backend reports that it is not built");
  }

  std::error_code ec;
  fs::remove_all(root, ec);
  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
