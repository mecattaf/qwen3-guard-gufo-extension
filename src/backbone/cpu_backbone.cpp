// CPU backend of the Qwen3 dense backbone: fp32 arithmetic on BF16 weights.
//
// The layer order, the fused q/k/v and gate/up weight stacking and the
// last-layer trim follow gufo src/models/qwen3_reranker/engine.cpp at 06aea4c2
// (MIT, gufo contributors); the arithmetic follows transformers'
// modeling_qwen3.py (see cpu_ops.hpp). Changed from the reranker: host memory
// instead of device buffers, a K/V cache per sequence instead of independent
// pairs, so a sequence can grow token by token, and any Qwen3 dense shape.
#include "src/backbone/cpu_backbone.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/cpu_ops.hpp"
#include "src/backbone/tensor_file.hpp"
#include "src/backbone/thread_pool.hpp"

namespace gufo::models::qwen3_guard::backbone {
namespace {

// Rows per pass through the stack: bounds the activation buffers; the result
// does not depend on it (cpu_ops.hpp, "Exactness rule").
constexpr int kChunkRows = 256;
// Weight rows converted to fp32 together and reused across the rows of x.
constexpr int kWeightBlock = 8;

std::vector<float> ToF32(const std::vector<std::uint16_t>& v) {
  std::vector<float> out(v.size());
  cpu::Bf16RowToF32(v.data(), static_cast<int>(v.size()), out.data());
  return out;
}

class CpuState final : public SequenceState {
public:
  CpuState(int layers, int capacity, int width)
      : cap(capacity),
        width(width),
        k(static_cast<std::size_t>(layers)),
        v(static_cast<std::size_t>(layers)) {}
  [[nodiscard]] int length() const override { return len; }
  [[nodiscard]] int capacity() const override { return cap; }
  [[nodiscard]] std::size_t bytes() const override {
    std::size_t b = 0;
    for (std::size_t l = 0; l < k.size(); ++l)
      b += (k[l].capacity() + v[l].capacity()) * sizeof(float);
    return b;
  }
  // Grows the K/V rows to hold `positions`, doubling as a vector would but
  // never past the state's capacity, so bytes() stays within the budget a
  // caller computed from capacity() (StateBytesPerPosition).
  void Reserve(int positions) {
    const std::size_t w = static_cast<std::size_t>(width);
    const std::size_t need = static_cast<std::size_t>(positions) * w;
    const std::size_t limit = static_cast<std::size_t>(cap) * w;
    for (std::size_t l = 0; l < k.size(); ++l) {
      if (k[l].size() >= need)
        continue;
      if (k[l].capacity() < need) {
        const std::size_t grown = std::min(limit, std::max(need, 2 * k[l].capacity()));
        k[l].reserve(grown);
        v[l].reserve(grown);
      }
      k[l].resize(need);
      v[l].resize(need);
    }
  }

  int len{0};
  int cap{0};
  int width{0};  // kv_heads * head_dim
  std::vector<std::vector<float>> k, v;
};

struct LayerWeights {
  std::vector<float> in_norm, post_norm, q_norm, k_norm;
  std::vector<std::uint16_t> wqkv;  // q rows, then k rows, then v rows
  std::vector<std::uint16_t> wo;
  std::vector<std::uint16_t> wgu;  // gate rows, then up rows
  std::vector<std::uint16_t> wd;
};

class CpuBackbone final : public Backbone {
public:
  CpuBackbone(const Config& cfg, const BackboneOptions& opts)
      : cfg_(cfg), opts_(opts) {
    int threads = opts.threads;
    if (threads <= 0) {
      const unsigned hw = std::thread::hardware_concurrency();
      threads = std::clamp(static_cast<int>(hw == 0 ? 1 : hw), 1, 16);
    }
    pool_ = std::make_unique<ThreadPool>(threads);
  }

  void Load(TensorFile& tf);

  [[nodiscard]] const Config& config() const override { return cfg_; }
  [[nodiscard]] Backend backend() const override { return Backend::kCpu; }

  [[nodiscard]] std::unique_ptr<SequenceState> NewState(int capacity) override {
    if (capacity <= 0)
      throw std::invalid_argument("state capacity must be positive");
    return std::make_unique<CpuState>(cfg_.layers, capacity,
                                      cfg_.kv_heads * cfg_.head_dim);
  }

  [[nodiscard]] std::unique_ptr<SequenceState> Clone(const SequenceState& state,
                                                     int length,
                                                     int capacity) override {
    const auto* s = dynamic_cast<const CpuState*>(&state);
    if (s == nullptr)
      throw std::invalid_argument("sequence state belongs to another backend");
    const int n = length < 0 ? s->len : std::min(length, s->len);
    if (capacity < n)
      throw std::invalid_argument("clone capacity below its length");
    auto out = std::make_unique<CpuState>(cfg_.layers, capacity, s->width);
    out->Reserve(n);
    const std::size_t count =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(s->width);
    for (std::size_t l = 0; l < s->k.size(); ++l) {
      std::copy_n(s->k[l].begin(), count, out->k[l].begin());
      std::copy_n(s->v[l].begin(), count, out->v[l].begin());
    }
    out->len = n;
    return out;
  }

  void Truncate(SequenceState& state, int length) override {
    auto* s = dynamic_cast<CpuState*>(&state);
    if (s == nullptr)
      throw std::invalid_argument("sequence state belongs to another backend");
    s->len = std::clamp(length, 0, s->len);
  }

  bool Forward(SequenceState& state, std::span<const std::int32_t> ids,
               std::span<const int> keep, float* hidden,
               const std::function<bool()>& cancelled) override;

  [[nodiscard]] bool HasOutputHead() const override {
    return out_head_ != nullptr;
  }
  void Logits(const float* hidden, int rows,
              std::span<const std::int32_t> vocab_ids, float* out) override;

  [[nodiscard]] std::size_t WeightBytes() const override {
    return weight_bytes_;
  }
  [[nodiscard]] std::size_t StateBytesPerPosition() const override {
    return static_cast<std::size_t>(cfg_.layers) * 2 *
           static_cast<std::size_t>(cfg_.kv_heads * cfg_.head_dim) *
           sizeof(float);
  }
  [[nodiscard]] std::string Describe() const override { return describe_; }

private:
  // y[i * n + r] = dot(x[i * k ...], w[r * k ...]) for i < m, r < n.
  void MatMul(const float* x, int m, int k, const std::uint16_t* w, int n,
              float* y);

  Config cfg_;
  BackboneOptions opts_;
  std::unique_ptr<ThreadPool> pool_;
  std::vector<LayerWeights> layers_;
  std::vector<std::uint16_t> embed_;
  std::vector<float> final_norm_;
  std::vector<std::uint16_t> lm_head_;
  const std::uint16_t* out_head_{nullptr};
  std::vector<float> inv_freq_;
  std::size_t weight_bytes_{0};
  std::string describe_;
};

void CpuBackbone::Load(TensorFile& tf) {
  using U = std::uint64_t;
  const U H = static_cast<U>(cfg_.hidden), I = static_cast<U>(cfg_.inter),
          D = static_cast<U>(cfg_.head_dim),
          QW = static_cast<U>(cfg_.heads) * D,
          KW = static_cast<U>(cfg_.kv_heads) * D,
          V = static_cast<U>(cfg_.vocab);
  auto bytes = [&](const auto& vec) {
    weight_bytes_ += vec.size() * sizeof(vec[0]);
  };
  embed_ = tf.ReadBf16("model.embed_tokens.weight", {V, H});
  bytes(embed_);
  final_norm_ = ToF32(tf.ReadBf16("model.norm.weight", {H}));
  bytes(final_norm_);
  layers_.resize(static_cast<std::size_t>(cfg_.layers));
  auto stack = [&](std::vector<std::uint16_t>& dst,
                   const std::vector<std::uint16_t>& part) {
    dst.insert(dst.end(), part.begin(), part.end());
  };
  for (int l = 0; l < cfg_.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    LayerWeights& w = layers_[static_cast<std::size_t>(l)];
    w.in_norm = ToF32(tf.ReadBf16(p + "input_layernorm.weight", {H}));
    w.post_norm =
        ToF32(tf.ReadBf16(p + "post_attention_layernorm.weight", {H}));
    w.q_norm = ToF32(tf.ReadBf16(p + "self_attn.q_norm.weight", {D}));
    w.k_norm = ToF32(tf.ReadBf16(p + "self_attn.k_norm.weight", {D}));
    w.wqkv.reserve((QW + 2 * KW) * H);
    stack(w.wqkv, tf.ReadBf16(p + "self_attn.q_proj.weight", {QW, H}));
    stack(w.wqkv, tf.ReadBf16(p + "self_attn.k_proj.weight", {KW, H}));
    stack(w.wqkv, tf.ReadBf16(p + "self_attn.v_proj.weight", {KW, H}));
    w.wo = tf.ReadBf16(p + "self_attn.o_proj.weight", {H, QW});
    w.wgu.reserve(2 * I * H);
    stack(w.wgu, tf.ReadBf16(p + "mlp.gate_proj.weight", {I, H}));
    stack(w.wgu, tf.ReadBf16(p + "mlp.up_proj.weight", {I, H}));
    w.wd = tf.ReadBf16(p + "mlp.down_proj.weight", {H, I});
    bytes(w.in_norm);
    bytes(w.post_norm);
    bytes(w.q_norm);
    bytes(w.k_norm);
    bytes(w.wqkv);
    bytes(w.wo);
    bytes(w.wgu);
    bytes(w.wd);
  }
  std::string head = "none";
  if (opts_.output_head) {
    const bool stored = tf.Has("lm_head.weight");
    if (!cfg_.tied) {
      if (!stored)
        throw std::runtime_error(
            "missing tensor lm_head.weight (tie_word_embeddings is false)");
      lm_head_ = tf.ReadBf16("lm_head.weight", {V, H});
      out_head_ = lm_head_.data();
      bytes(lm_head_);
      head = "lm_head.weight";
    } else if (stored && opts_.prefer_stored_lm_head) {
      lm_head_ = tf.ReadBf16("lm_head.weight", {V, H});
      out_head_ = lm_head_.data();
      bytes(lm_head_);
      head = "lm_head.weight (preferred over the tied embedding)";
    } else {
      out_head_ = embed_.data();
      head = "tied embedding";
      if (stored) {
        const bool same = tf.ReadBf16("lm_head.weight", {V, H}) == embed_;
        head += same ? " (the stored lm_head.weight is identical)"
                     : " (the stored lm_head.weight differs and is unused)";
      }
    }
  }
  // transformers' default RoPE init, in float32:
  // inv_freq = 1 / base ** (arange(0, dim, 2) / dim).
  const int half = cfg_.head_dim / 2;
  inv_freq_.resize(static_cast<std::size_t>(half));
  for (int i = 0; i < half; ++i) {
    const float e = static_cast<float>(2 * i) / static_cast<float>(cfg_.head_dim);
    inv_freq_[static_cast<std::size_t>(i)] =
        1.0F / std::pow(static_cast<float>(cfg_.rope_theta), e);
  }
  std::ostringstream d;
  d << "cpu backbone: " << cfg_.layers << " layers x " << cfg_.hidden
    << ", heads " << cfg_.heads << "/" << cfg_.kv_heads << " x "
    << cfg_.head_dim << ", fp32 compute on BF16 weights, " << pool_->size()
    << " threads, output head: " << head;
  describe_ = d.str();
}

void CpuBackbone::MatMul(const float* x, int m, int k, const std::uint16_t* w,
                         int n, float* y) {
  const std::size_t blocks =
      static_cast<std::size_t>((n + kWeightBlock - 1) / kWeightBlock);
  const std::size_t sk = static_cast<std::size_t>(k);
  const std::size_t sn = static_cast<std::size_t>(n);
  pool_->For(blocks, [&](std::size_t b0, std::size_t b1) {
    thread_local std::vector<float> wf;
    if (wf.size() < kWeightBlock * sk)
      wf.resize(kWeightBlock * sk);
    for (std::size_t b = b0; b < b1; ++b) {
      const int r0 = static_cast<int>(b) * kWeightBlock;
      const int r1 = std::min(n, r0 + kWeightBlock);
      for (int r = r0; r < r1; ++r)
        cpu::Bf16RowToF32(w + static_cast<std::size_t>(r) * sk, k,
                          wf.data() + static_cast<std::size_t>(r - r0) * sk);
      for (int i = 0; i < m; ++i) {
        const float* xi = x + static_cast<std::size_t>(i) * sk;
        float* yi = y + static_cast<std::size_t>(i) * sn;
        for (int r = r0; r < r1; ++r)
          yi[r] = cpu::Dot(xi, wf.data() + static_cast<std::size_t>(r - r0) * sk,
                           k);
      }
    }
  });
}

void CpuBackbone::Logits(const float* hidden, int rows,
                         std::span<const std::int32_t> vocab_ids, float* out) {
  if (out_head_ == nullptr)
    throw std::logic_error("this backbone was loaded without an output head");
  const int H = cfg_.hidden;
  if (vocab_ids.empty()) {
    MatMul(hidden, rows, H, out_head_, cfg_.vocab, out);
    return;
  }
  for (const std::int32_t id : vocab_ids)
    if (id < 0 || id >= cfg_.vocab)
      throw std::invalid_argument("vocabulary id out of range");
  const std::size_t n = vocab_ids.size();
  pool_->For(n, [&](std::size_t j0, std::size_t j1) {
    std::vector<float> wf(static_cast<std::size_t>(H));
    for (std::size_t j = j0; j < j1; ++j) {
      cpu::Bf16RowToF32(
          out_head_ + static_cast<std::size_t>(vocab_ids[j]) * H, H, wf.data());
      for (int r = 0; r < rows; ++r)
        out[static_cast<std::size_t>(r) * n + j] =
            cpu::Dot(hidden + static_cast<std::size_t>(r) * H, wf.data(), H);
    }
  });
}

bool CpuBackbone::Forward(SequenceState& state,
                          std::span<const std::int32_t> ids,
                          std::span<const int> keep, float* hidden,
                          const std::function<bool()>& cancelled) {
  auto* s = dynamic_cast<CpuState*>(&state);
  if (s == nullptr)
    throw std::invalid_argument("sequence state belongs to another backend");
  const int n = static_cast<int>(ids.size());
  for (std::size_t i = 0; i < keep.size(); ++i) {
    if (keep[i] < 0 || keep[i] >= n || (i > 0 && keep[i] <= keep[i - 1]))
      throw std::invalid_argument("kept rows must be ascending row indices");
  }
  if (n == 0)
    return true;
  const int base = s->len;
  if (base + n > s->cap)
    throw std::invalid_argument(
        "the sequence would hold " + std::to_string(base + n) +
        " positions; its limit is " + std::to_string(s->cap));
  for (const std::int32_t id : ids)
    if (id < 0 || id >= cfg_.vocab)
      throw std::invalid_argument("token id " + std::to_string(id) +
                                  " is out of range");
  s->Reserve(base + n);

  const int H = cfg_.hidden, D = cfg_.head_dim, NH = cfg_.heads,
            NKV = cfg_.kv_heads, I = cfg_.inter, L = cfg_.layers;
  const int QW = NH * D, KW = NKV * D, QKV = QW + 2 * KW, half = D / 2;
  const int group = NH / NKV;
  const float eps = cfg_.eps;
  const float scale = 1.0F / std::sqrt(static_cast<float>(D));
  const std::size_t sH = static_cast<std::size_t>(H);

  std::size_t keep_pos = 0;
  for (int c0 = 0; c0 < n; c0 += kChunkRows) {
    const int c1 = std::min(n, c0 + kChunkRows);
    const int rows = c1 - c0;
    const std::size_t sr = static_cast<std::size_t>(rows);
    const std::size_t keep_begin = keep_pos;
    std::vector<int> kept;  // chunk-local rows to keep
    while (keep_pos < keep.size() && keep[keep_pos] < c1) {
      kept.push_back(keep[keep_pos] - c0);
      ++keep_pos;
    }
    std::vector<int> all(sr);
    std::iota(all.begin(), all.end(), 0);

    std::vector<float> x(sr * sH), xn(sr * sH), tmp(sr * sH);
    std::vector<float> qkv(sr * static_cast<std::size_t>(QKV));
    std::vector<float> q(sr * static_cast<std::size_t>(QW));
    std::vector<float> ctx(sr * static_cast<std::size_t>(QW));
    std::vector<float> gu(sr * 2 * static_cast<std::size_t>(I));
    std::vector<float> act(sr * static_cast<std::size_t>(I));
    std::vector<float> cs(sr * static_cast<std::size_t>(half)),
        sn(sr * static_cast<std::size_t>(half));
    for (int r = 0; r < rows; ++r) {
      const float pos = static_cast<float>(base + c0 + r);
      for (int i = 0; i < half; ++i) {
        const float a = pos * inv_freq_[static_cast<std::size_t>(i)];
        cs[static_cast<std::size_t>(r * half + i)] = std::cos(a);
        sn[static_cast<std::size_t>(r * half + i)] = std::sin(a);
      }
    }
    for (int r = 0; r < rows; ++r)
      cpu::Bf16RowToF32(
          embed_.data() + static_cast<std::size_t>(ids[static_cast<std::size_t>(c0 + r)]) * sH,
          H, x.data() + static_cast<std::size_t>(r) * sH);

    for (int l = 0; l < L; ++l) {
      if (cancelled && cancelled())
        return false;
      const LayerWeights& w = layers_[static_cast<std::size_t>(l)];
      const bool last = l == L - 1;
      float* kc = s->k[static_cast<std::size_t>(l)].data();
      float* vc = s->v[static_cast<std::size_t>(l)].data();

      pool_->For(sr, [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r)
          cpu::RmsNorm(x.data() + r * sH, H, w.in_norm.data(), eps,
                       xn.data() + r * sH);
      });
      MatMul(xn.data(), rows, H, w.wqkv.data(), QKV, qkv.data());
      // q/k norm and RoPE; K and V go to the cache at their positions.
      pool_->For(sr, [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
          const float* row = qkv.data() + r * static_cast<std::size_t>(QKV);
          const float* c = cs.data() + r * static_cast<std::size_t>(half);
          const float* si = sn.data() + r * static_cast<std::size_t>(half);
          for (int h = 0; h < NH; ++h) {
            float* qh = q.data() + r * static_cast<std::size_t>(QW) +
                        static_cast<std::size_t>(h * D);
            cpu::RmsNorm(row + h * D, D, w.q_norm.data(), eps, qh);
            cpu::Rope(qh, D, c, si);
          }
          const std::size_t pos = static_cast<std::size_t>(base + c0) + r;
          for (int h = 0; h < NKV; ++h) {
            float* kh = kc + pos * static_cast<std::size_t>(KW) +
                        static_cast<std::size_t>(h * D);
            cpu::RmsNorm(row + QW + h * D, D, w.k_norm.data(), eps, kh);
            cpu::Rope(kh, D, c, si);
            std::copy_n(row + QW + KW + h * D, D,
                        vc + pos * static_cast<std::size_t>(KW) +
                            static_cast<std::size_t>(h * D));
          }
        }
      });
      // The last layer's attention and MLP run only for the kept rows: the
      // other rows' outputs are never read (their K/V are already stored).
      const std::vector<int>& active = last ? kept : all;
      const int na = static_cast<int>(active.size());
      if (na == 0)
        continue;
      const std::size_t sa = static_cast<std::size_t>(na);
      pool_->For(sa * static_cast<std::size_t>(NH), [&](std::size_t j0,
                                                         std::size_t j1) {
        std::vector<float> sc;
        for (std::size_t j = j0; j < j1; ++j) {
          const std::size_t ai = j / static_cast<std::size_t>(NH);
          const int h = static_cast<int>(j % static_cast<std::size_t>(NH));
          const int r = active[ai];
          const int pos = base + c0 + r;
          const int kvh = h / group;
          const float* qv = q.data() + static_cast<std::size_t>(r) * QW +
                            static_cast<std::size_t>(h * D);
          sc.resize(static_cast<std::size_t>(pos) + 1);
          float mx = -std::numeric_limits<float>::infinity();
          for (int t = 0; t <= pos; ++t) {
            const float* kt = kc + static_cast<std::size_t>(t) * KW +
                              static_cast<std::size_t>(kvh * D);
            const float v = cpu::Dot(qv, kt, D) * scale;
            sc[static_cast<std::size_t>(t)] = v;
            mx = std::max(mx, v);
          }
          float sum = 0.0F;
          for (int t = 0; t <= pos; ++t) {
            const float e = std::exp(sc[static_cast<std::size_t>(t)] - mx);
            sc[static_cast<std::size_t>(t)] = e;
            sum += e;
          }
          const float inv = 1.0F / sum;
          float* o = ctx.data() + ai * static_cast<std::size_t>(QW) +
                     static_cast<std::size_t>(h * D);
          std::fill(o, o + D, 0.0F);
          for (int t = 0; t <= pos; ++t) {
            const float p = sc[static_cast<std::size_t>(t)] * inv;
            const float* vt = vc + static_cast<std::size_t>(t) * KW +
                              static_cast<std::size_t>(kvh * D);
            for (int d = 0; d < D; ++d)
              o[d] += p * vt[d];
          }
        }
      });
      MatMul(ctx.data(), na, QW, w.wo.data(), H, tmp.data());
      for (int a = 0; a < na; ++a) {
        float* xr = x.data() + static_cast<std::size_t>(active[static_cast<std::size_t>(a)]) * sH;
        const float* t = tmp.data() + static_cast<std::size_t>(a) * sH;
        for (int i = 0; i < H; ++i)
          xr[i] = xr[i] + t[i];
      }
      pool_->For(sa, [&](std::size_t a0, std::size_t a1) {
        for (std::size_t a = a0; a < a1; ++a)
          cpu::RmsNorm(x.data() + static_cast<std::size_t>(active[a]) * sH, H,
                       w.post_norm.data(), eps, xn.data() + a * sH);
      });
      MatMul(xn.data(), na, H, w.wgu.data(), 2 * I, gu.data());
      pool_->For(sa, [&](std::size_t a0, std::size_t a1) {
        for (std::size_t a = a0; a < a1; ++a) {
          const float* g = gu.data() + a * 2 * static_cast<std::size_t>(I);
          float* o = act.data() + a * static_cast<std::size_t>(I);
          for (int i = 0; i < I; ++i)
            o[i] = cpu::Silu(g[i]) * g[I + i];
        }
      });
      MatMul(act.data(), na, I, w.wd.data(), H, tmp.data());
      for (int a = 0; a < na; ++a) {
        float* xr = x.data() + static_cast<std::size_t>(active[static_cast<std::size_t>(a)]) * sH;
        const float* t = tmp.data() + static_cast<std::size_t>(a) * sH;
        for (int i = 0; i < H; ++i)
          xr[i] = xr[i] + t[i];
      }
    }
    for (std::size_t i = 0; i < kept.size(); ++i)
      cpu::RmsNorm(x.data() + static_cast<std::size_t>(kept[i]) * sH, H,
                   final_norm_.data(), eps, hidden + (keep_begin + i) * sH);
  }
  s->len = base + n;
  return true;
}

}  // namespace

std::unique_ptr<Backbone> CreateCpuBackbone(const std::string& dir,
                                            const BackboneOptions& options,
                                            std::string* err) {
  Config cfg;
  if (!ReadConfig(dir, &cfg, err))
    return nullptr;
  auto tf = TensorFile::Open(dir + "/model.safetensors", err);
  if (!tf)
    return nullptr;
  try {
    auto b = std::make_unique<CpuBackbone>(cfg, options);
    b->Load(*tf);
    return b;
  } catch (const std::exception& e) {
    if (err != nullptr)
      *err = e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::qwen3_guard::backbone
