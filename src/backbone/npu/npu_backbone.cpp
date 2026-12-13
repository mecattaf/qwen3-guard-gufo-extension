// See npu_backbone.hpp. The layer loop is the CPU backend's
// (src/backbone/cpu_backbone.cpp: the same row operations in the same order,
// so an exact Gemm reproduces its bits) with every matrix product sent to the
// Gemm, as lfm3-gufo-extension npu/backbone.cpp at cd7b8514 (MIT, Copyright
// (c) 2026 gufo contributors) sends them to its Dense: the stacked q/k/v and
// gate/up matrices, the format by the forward's row count (lfm3's kQ8Rows),
// and prompts processed in chunks of up to 512 rows (lfm3's kChunkRows; run
// one after another here, not pipelined).
#include "src/backbone/npu/npu_backbone.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/cpu_ops.hpp"
#include "src/backbone/tensor_file.hpp"
#include "src/backbone/thread_pool.hpp"

namespace gufo::models::qwen3_guard::backbone::npu {
namespace {

// Rows per pass through the stack (lfm3 backbone.cpp kChunkRows).
constexpr int kChunkRows = 512;
constexpr int kFormats = 3;

int Index(NpuFormat f) { return static_cast<int>(f); }

std::vector<float> ToF32(const std::vector<std::uint16_t>& v) {
  std::vector<float> out(v.size());
  cpu::Bf16RowToF32(v.data(), static_cast<int>(v.size()), out.data());
  return out;
}

class NpuState final : public SequenceState {
public:
  NpuState(int layers, int capacity, int width)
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
  // As the CPU backend's state: grows by doubling, never past capacity.
  void Reserve(int positions) {
    const std::size_t w = static_cast<std::size_t>(width);
    const std::size_t need = static_cast<std::size_t>(positions) * w;
    const std::size_t limit = static_cast<std::size_t>(cap) * w;
    for (std::size_t l = 0; l < k.size(); ++l) {
      if (k[l].size() >= need)
        continue;
      if (k[l].capacity() < need) {
        const std::size_t grown =
            std::min(limit, std::max(need, 2 * k[l].capacity()));
        k[l].reserve(grown);
        v[l].reserve(grown);
      }
      k[l].resize(need);
      v[l].resize(need);
    }
  }

  int len{0};
  int cap{0};
  int width{0};
  std::vector<std::vector<float>> k, v;
};

struct Layer {
  std::vector<float> in_norm, post_norm, q_norm, k_norm;
  // Matrix ids per format (-1 where the format is unused).
  int qkv[kFormats]{-1, -1, -1};
  int o[kFormats]{-1, -1, -1};
  int gu[kFormats]{-1, -1, -1};
  int down[kFormats]{-1, -1, -1};
};

class NpuBackbone final : public Backbone {
public:
  NpuBackbone(const Config& cfg, const BackboneOptions& opts,
              std::unique_ptr<Gemm> gemm)
      : cfg_(cfg), opts_(opts), gemm_(std::move(gemm)) {
    int threads = opts.threads;
    if (threads <= 0) {
      const unsigned hw = std::thread::hardware_concurrency();
      threads = std::clamp(static_cast<int>(hw == 0 ? 1 : hw), 1, 16);
    }
    pool_ = std::make_unique<ThreadPool>(threads);
  }

  void Load(TensorFile& tf);

  [[nodiscard]] const Config& config() const override { return cfg_; }
  [[nodiscard]] Backend backend() const override { return Backend::kNpu; }

  [[nodiscard]] std::unique_ptr<SequenceState> NewState(int capacity) override {
    if (capacity <= 0)
      throw std::invalid_argument("state capacity must be positive");
    return std::make_unique<NpuState>(cfg_.layers, capacity,
                                      cfg_.kv_heads * cfg_.head_dim);
  }

  [[nodiscard]] std::unique_ptr<SequenceState> Clone(const SequenceState& state,
                                                     int length,
                                                     int capacity) override {
    const auto* s = dynamic_cast<const NpuState*>(&state);
    if (s == nullptr)
      throw std::invalid_argument("sequence state belongs to another backend");
    const int n = length < 0 ? s->len : std::min(length, s->len);
    if (capacity < n)
      throw std::invalid_argument("clone capacity below its length");
    auto out = std::make_unique<NpuState>(cfg_.layers, capacity, s->width);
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
    auto* s = dynamic_cast<NpuState*>(&state);
    if (s == nullptr)
      throw std::invalid_argument("sequence state belongs to another backend");
    s->len = std::clamp(length, 0, s->len);
  }

  bool Forward(SequenceState& state, std::span<const std::int32_t> ids,
               std::span<const int> keep, float* hidden,
               const std::function<bool()>& cancelled) override;

  [[nodiscard]] bool HasOutputHead() const override { return false; }
  void Logits(const float*, int, std::span<const std::int32_t>,
              float*) override {
    throw std::logic_error("the npu backend has no output head");
  }

  [[nodiscard]] std::size_t WeightBytes() const override {
    return host_bytes_ + gemm_->WeightBytes();
  }
  [[nodiscard]] std::size_t StateBytesPerPosition() const override {
    return static_cast<std::size_t>(cfg_.layers) * 2 *
           static_cast<std::size_t>(cfg_.kv_heads * cfg_.head_dim) *
           sizeof(float);
  }
  [[nodiscard]] std::string Describe() const override { return describe_; }

  NpuCounters counters;

private:
  // y [rows][n] = x [rows][k] W^T with the matrix of `ids` in `f`.
  void Product(const int (&ids)[kFormats], NpuFormat f, const float* x,
               int rows, float* y) {
    const int id = ids[Index(f)];
    if (id < 0)
      throw std::logic_error("npu backbone: product not uploaded in this format");
    gemm_->Run(id, x, rows, y);
  }

  Config cfg_;
  BackboneOptions opts_;
  std::unique_ptr<Gemm> gemm_;
  std::unique_ptr<ThreadPool> pool_;
  std::vector<Layer> layers_;
  std::vector<std::uint16_t> embed_;
  std::vector<float> final_norm_;
  std::vector<float> inv_freq_;
  std::size_t host_bytes_{0};
  std::string describe_;
};

void NpuBackbone::Load(TensorFile& tf) {
  using U = std::uint64_t;
  const U H = static_cast<U>(cfg_.hidden), I = static_cast<U>(cfg_.inter),
          D = static_cast<U>(cfg_.head_dim),
          QW = static_cast<U>(cfg_.heads) * D,
          KW = static_cast<U>(cfg_.kv_heads) * D,
          V = static_cast<U>(cfg_.vocab);
  const NpuFormats& fm = opts_.npu_formats;
  std::vector<NpuFormat> formats{fm.few};
  if (fm.many != fm.few)
    formats.push_back(fm.many);
  embed_ = tf.ReadBf16("model.embed_tokens.weight", {V, H});
  final_norm_ = ToF32(tf.ReadBf16("model.norm.weight", {H}));
  host_bytes_ = embed_.size() * 2 + final_norm_.size() * 4;
  layers_.resize(static_cast<std::size_t>(cfg_.layers));
  auto stack = [&](std::initializer_list<std::pair<std::string, std::vector<U>>> parts) {
    std::vector<std::uint16_t> out;
    for (const auto& [name, shape] : parts) {
      const auto t = tf.ReadBf16(name, shape);
      out.insert(out.end(), t.begin(), t.end());
    }
    return out;
  };
  auto upload = [&](int (&ids)[kFormats], const std::vector<std::uint16_t>& w,
                    U n, U k) {
    for (const NpuFormat f : formats)
      ids[Index(f)] = gemm_->Upload(f, static_cast<int>(n), static_cast<int>(k),
                                    w.data());
  };
  for (int l = 0; l < cfg_.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    Layer& w = layers_[static_cast<std::size_t>(l)];
    w.in_norm = ToF32(tf.ReadBf16(p + "input_layernorm.weight", {H}));
    w.post_norm =
        ToF32(tf.ReadBf16(p + "post_attention_layernorm.weight", {H}));
    w.q_norm = ToF32(tf.ReadBf16(p + "self_attn.q_norm.weight", {D}));
    w.k_norm = ToF32(tf.ReadBf16(p + "self_attn.k_norm.weight", {D}));
    host_bytes_ += (2 * H + 2 * D) * 4;
    upload(w.qkv,
           stack({{p + "self_attn.q_proj.weight", {QW, H}},
                  {p + "self_attn.k_proj.weight", {KW, H}},
                  {p + "self_attn.v_proj.weight", {KW, H}}}),
           QW + 2 * KW, H);
    upload(w.o, stack({{p + "self_attn.o_proj.weight", {H, QW}}}), H, QW);
    upload(w.gu,
           stack({{p + "mlp.gate_proj.weight", {I, H}},
                  {p + "mlp.up_proj.weight", {I, H}}}),
           2 * I, H);
    upload(w.down, stack({{p + "mlp.down_proj.weight", {H, I}}}), H, I);
  }
  // transformers' default RoPE init in float32, as the CPU backend.
  const int half = cfg_.head_dim / 2;
  inv_freq_.resize(static_cast<std::size_t>(half));
  for (int i = 0; i < half; ++i) {
    const float e =
        static_cast<float>(2 * i) / static_cast<float>(cfg_.head_dim);
    inv_freq_[static_cast<std::size_t>(i)] =
        1.0F / std::pow(static_cast<float>(cfg_.rope_theta), e);
  }
  std::ostringstream d;
  d << "npu backbone: " << cfg_.layers << " layers x " << cfg_.hidden
    << ", heads " << cfg_.heads << "/" << cfg_.kv_heads << " x "
    << cfg_.head_dim << "; products on " << gemm_->Describe() << ", "
    << FormatName(fm.few) << " for forwards of at most " << kFewRows
    << " rows, " << FormatName(fm.many) << " above; host ops fp32 on "
    << pool_->size() << " threads; no output head";
  describe_ = d.str();
}

bool NpuBackbone::Forward(SequenceState& state,
                          std::span<const std::int32_t> ids,
                          std::span<const int> keep, float* hidden,
                          const std::function<bool()>& cancelled) {
  auto* s = dynamic_cast<NpuState*>(&state);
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
  // The forward's format: by its row count, for every product of every
  // chunk and layer (the trimmed last layer included), so a row's result
  // depends only on its tokens and this choice.
  const NpuFormat fmt = opts_.npu_formats.For(n);
  ++counters.forwards[Index(fmt)];
  counters.rows[Index(fmt)] += n;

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
          embed_.data() +
              static_cast<std::size_t>(ids[static_cast<std::size_t>(c0 + r)]) * sH,
          H, x.data() + static_cast<std::size_t>(r) * sH);

    for (int l = 0; l < L; ++l) {
      if (cancelled && cancelled())
        return false;  // the state keeps its length before the call
      const Layer& w = layers_[static_cast<std::size_t>(l)];
      const bool last = l == L - 1;
      float* kc = s->k[static_cast<std::size_t>(l)].data();
      float* vc = s->v[static_cast<std::size_t>(l)].data();

      pool_->For(sr, [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r)
          cpu::RmsNorm(x.data() + r * sH, H, w.in_norm.data(), eps,
                       xn.data() + r * sH);
      });
      Product(w.qkv, fmt, xn.data(), rows, qkv.data());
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
      // The last layer's attention and MLP run only for the kept rows.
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
      Product(w.o, fmt, ctx.data(), na, tmp.data());
      for (int a = 0; a < na; ++a) {
        float* xr =
            x.data() + static_cast<std::size_t>(active[static_cast<std::size_t>(a)]) * sH;
        const float* t = tmp.data() + static_cast<std::size_t>(a) * sH;
        for (int i = 0; i < H; ++i)
          xr[i] = xr[i] + t[i];
      }
      pool_->For(sa, [&](std::size_t a0, std::size_t a1) {
        for (std::size_t a = a0; a < a1; ++a)
          cpu::RmsNorm(x.data() + static_cast<std::size_t>(active[a]) * sH, H,
                       w.post_norm.data(), eps, xn.data() + a * sH);
      });
      Product(w.gu, fmt, xn.data(), na, gu.data());
      pool_->For(sa, [&](std::size_t a0, std::size_t a1) {
        for (std::size_t a = a0; a < a1; ++a) {
          const float* g = gu.data() + a * 2 * static_cast<std::size_t>(I);
          float* o = act.data() + a * static_cast<std::size_t>(I);
          for (int i = 0; i < I; ++i)
            o[i] = cpu::Silu(g[i]) * g[I + i];
        }
      });
      Product(w.down, fmt, act.data(), na, tmp.data());
      for (int a = 0; a < na; ++a) {
        float* xr =
            x.data() + static_cast<std::size_t>(active[static_cast<std::size_t>(a)]) * sH;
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

std::unique_ptr<Backbone> CreateNpuBackbone(const std::string& dir,
                                            const BackboneOptions& options,
                                            std::unique_ptr<Gemm> gemm,
                                            std::string* err) {
  if (gemm == nullptr) {
    if (err != nullptr)
      *err = "npu backbone: no Gemm";
    return nullptr;
  }
  if (options.output_head) {
    if (err != nullptr)
      *err = "the npu backend has no output head; it serves qwen3guard-stream";
    return nullptr;
  }
  Config cfg;
  if (!ReadConfig(dir, &cfg, err))
    return nullptr;
  auto tf = TensorFile::Open(dir + "/model.safetensors", err);
  if (!tf)
    return nullptr;
  try {
    auto b = std::make_unique<NpuBackbone>(cfg, options, std::move(gemm));
    b->Load(*tf);
    return b;
  } catch (const std::exception& e) {
    if (err != nullptr)
      *err = std::string("npu backbone: ") + e.what();
    return nullptr;
  }
}

const NpuCounters* CountersOf(const Backbone& b) {
  const auto* n = dynamic_cast<const NpuBackbone*>(&b);
  return n != nullptr ? &n->counters : nullptr;
}

std::string_view FormatName(NpuFormat f) {
  switch (f) {
    case NpuFormat::kQ8x2:
      return "q8x2";
    case NpuFormat::kQ8x1:
      return "q8x1";
    case NpuFormat::kBfp16:
      return "bfp16";
  }
  return "unknown";
}

bool ParseFormat(std::string_view name, NpuFormat* out) {
  if (name == "q8x2")
    *out = NpuFormat::kQ8x2;
  else if (name == "q8x1")
    *out = NpuFormat::kQ8x1;
  else if (name == "bfp16")
    *out = NpuFormat::kBfp16;
  else
    return false;
  return true;
}

std::string NpuFormats::Name() const {
  return "few=" + std::string(FormatName(few)) + ",many=" +
         std::string(FormatName(many));
}

}  // namespace gufo::models::qwen3_guard::backbone::npu
