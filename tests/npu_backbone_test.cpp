// CPU test of the npu backend's host code and of its emulated number formats
// on the synthetic Qwen3Guard-Stream checkpoint of tests/stream_fixture.hpp
// (2 layers, hidden 64, 4/2 heads of 16, intermediate 96). Opens no NPU.
//   1. With an exact FP32 Gemm (the CPU backend's dot product, written here)
//      the npu backbone gives the CPU backend's bits: one forward, forwards of
//      1, 7 and 16 rows, kept-row subsets, other thread counts, clone and
//      truncate; cancellation; no output head; per-format forward routing.
//   2. EmulatedGemm against exact products: error bounds of Q8_0 in one and
//      two planes and of bfp16ebs8 derived from the formats; the bfp16
//      products against the encoder's blocks decoded here; row and thread
//      invariance (bit for bit).
//   3. The emulated npu backbone against the CPU backend, and split
//      invariance within a format.
//   4. RoPE: gufo::npu::host::RopeNeoxRow pairs (i, i + D/2) as the CPU
//      backend's rotate-half (equal on the same tables up to the fused
//      multiply-adds of gufo's -mfma build of host_ops.cpp); RopeNeox's
//      double-precision angles differ from transformers' float32 table by
//      the amount printed (Qwen3-0.6B: D 128, theta 1e6, 3072 positions).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <gufo/ext/experimental/npu.hpp>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

#include "src/backbone/backbone.hpp"
#include "src/backbone/cpu_ops.hpp"
#include "src/backbone/npu/emulated_gemm.hpp"
#include "src/backbone/npu/gemm.hpp"
#include "src/backbone/npu/npu_backbone.hpp"
#include "tests/stream_fixture.hpp"

namespace bb = gufo::models::qwen3_guard::backbone;
namespace npu = gufo::models::qwen3_guard::backbone::npu;
namespace tf = qwen3_guard_test;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

// y = x W^T with the CPU backend's dot product on the BF16 values.
class ExactGemm final : public npu::Gemm {
public:
  int Upload(npu::NpuFormat, int n, int k, const std::uint16_t* bf16) override {
    M m{n, k, std::vector<float>(static_cast<std::size_t>(n) * k)};
    bb::cpu::Bf16RowToF32(bf16, n * k, m.w.data());
    ms_.push_back(std::move(m));
    return static_cast<int>(ms_.size()) - 1;
  }
  void Run(int id, const float* x, int rows, float* y) override {
    const M& m = ms_.at(static_cast<std::size_t>(id));
    for (int r = 0; r < rows; ++r)
      for (int o = 0; o < m.n; ++o)
        y[static_cast<std::size_t>(r) * m.n + o] =
            bb::cpu::Dot(x + static_cast<std::size_t>(r) * m.k,
                         m.w.data() + static_cast<std::size_t>(o) * m.k, m.k);
  }
  [[nodiscard]] std::size_t WeightBytes() const override { return 0; }
  [[nodiscard]] std::string Describe() const override { return "exact fp32 (test)"; }

private:
  struct M {
    int n, k;
    std::vector<float> w;
  };
  std::vector<M> ms_;
};

std::vector<std::int32_t> Ids(int n, std::uint64_t seed) {
  tf::Rng r{seed};
  std::vector<std::int32_t> ids;
  for (int i = 0; i < n; ++i)
    ids.push_back(static_cast<std::int32_t>((r.Next() + 1.0) * 0.5 * 400) % 400);
  return ids;
}

std::vector<int> Range(int n) {
  std::vector<int> v(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i)
    v[static_cast<std::size_t>(i)] = i;
  return v;
}

// Hidden rows of `ids` fed in forwards of `step` rows (0: one forward).
std::vector<float> Run(bb::Backbone& b, const std::vector<std::int32_t>& ids,
                       int step) {
  const int H = b.config().hidden;
  const int n = static_cast<int>(ids.size());
  auto s = b.NewState(n);
  std::vector<float> h(static_cast<std::size_t>(n) * H);
  const int st = step <= 0 ? n : step;
  for (int i = 0; i < n; i += st) {
    const int m = std::min(st, n - i);
    std::vector<std::int32_t> part(ids.begin() + i, ids.begin() + i + m);
    b.Forward(*s, part, Range(m), h.data() + static_cast<std::size_t>(i) * H);
  }
  return h;
}

bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
double MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i)
    d = std::max(d, std::fabs(double(a[i]) - double(b[i])));
  return d;
}

std::unique_ptr<bb::Backbone> Npu(const fs::path& dir, std::unique_ptr<npu::Gemm> g,
                                  int threads, npu::NpuFormats f = {}) {
  bb::BackboneOptions o;
  o.threads = threads;
  o.backend = bb::Backend::kNpu;
  o.output_head = false;  // as StreamModel asks
  o.npu_formats = f;
  std::string err;
  auto b = npu::CreateNpuBackbone(dir.string(), o, std::move(g), &err);
  if (!b)
    std::printf("      load failed: %s\n", err.c_str());
  return b;
}

std::unique_ptr<bb::Backbone> Cpu(const fs::path& dir, int threads) {
  bb::BackboneOptions o;
  o.threads = threads;
  std::string err;
  auto b = bb::CreateBackbone(dir.string(), o, &err);
  if (!b)
    std::printf("      load failed: %s\n", err.c_str());
  return b;
}

// ---- 1. exact Gemm --------------------------------------------------------------
void TestExact(const fs::path& dir) {
  auto cpu = Cpu(dir, 3);
  auto exact = Npu(dir, std::make_unique<ExactGemm>(), 3);
  Expect(cpu && exact, "cpu and npu (exact Gemm) backbones load");
  if (!cpu || !exact)
    return;
  Expect(exact->backend() == bb::Backend::kNpu && !exact->HasOutputHead(),
         "the npu backbone reports npu and has no output head");
  const auto ids = Ids(41, 5);
  const auto want = Run(*cpu, ids, 0);
  Expect(Same(Run(*exact, ids, 0), want), "exact Gemm, one forward: the CPU backend's bits");
  Expect(Same(Run(*exact, ids, 1), want), "exact Gemm, 1-row forwards: the same bits");
  Expect(Same(Run(*exact, ids, 7), want), "exact Gemm, 7-row forwards: the same bits");
  Expect(Same(Run(*exact, ids, 16), want), "exact Gemm, 16-row forwards: the same bits");
  auto one = Npu(dir, std::make_unique<ExactGemm>(), 1);
  auto seven = Npu(dir, std::make_unique<ExactGemm>(), 7);
  Expect(one && seven && Same(Run(*one, ids, 0), want) && Same(Run(*seven, ids, 5), want),
         "exact Gemm on 1 and 7 threads: the same bits");

  // Kept rows: only the last layer's kept rows are computed.
  {
    const int H = exact->config().hidden;
    auto s = exact->NewState(64);
    std::vector<float> h(2 * static_cast<std::size_t>(H));
    const std::vector<int> keep{3, 40};
    exact->Forward(*s, ids, keep, h.data());
    bool ok = s->length() == 41;
    for (std::size_t i = 0; i < keep.size(); ++i)
      ok = ok && std::memcmp(h.data() + i * H,
                             want.data() + static_cast<std::size_t>(keep[i]) * H,
                             sizeof(float) * H) == 0;
    Expect(ok, "kept rows {3, 40}: those rows' bits");
    // Clone at 20 and continue: the full sequence's bits.
    auto c = exact->Clone(*s, 20, 64);
    std::vector<std::int32_t> rest(ids.begin() + 20, ids.end());
    std::vector<float> hr(rest.size() * static_cast<std::size_t>(H));
    exact->Forward(*c, rest, Range(static_cast<int>(rest.size())), hr.data());
    Expect(std::memcmp(hr.data(), want.data() + 20 * static_cast<std::size_t>(H),
                       hr.size() * sizeof(float)) == 0 &&
               c->length() == 41,
           "clone at 20 positions, then the rest: the same bits");
    exact->Truncate(*c, 30);
    std::vector<std::int32_t> tail(ids.begin() + 30, ids.end());
    std::vector<float> ht(tail.size() * static_cast<std::size_t>(H));
    exact->Forward(*c, tail, Range(static_cast<int>(tail.size())), ht.data());
    Expect(std::memcmp(ht.data(), want.data() + 30 * static_cast<std::size_t>(H),
                       ht.size() * sizeof(float)) == 0,
           "truncate to 30, then the rest: the same bits");
    // Cancellation: false, the state keeps its length.
    auto s2 = exact->NewState(64);
    std::vector<float> hc(41 * static_cast<std::size_t>(H));
    const bool done = exact->Forward(*s2, ids, Range(41), hc.data(), [] { return true; });
    Expect(!done && s2->length() == 0, "a cancelled forward returns false and adds nothing");
    bool threw = false;
    try {
      (void)exact->Forward(*s2, Ids(70, 1), Range(70), hc.data());
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Expect(threw, "a forward past the state's capacity is refused");
    threw = false;
    try {
      exact->Logits(h.data(), 1, std::vector<std::int32_t>{1}, h.data());
    } catch (const std::logic_error&) {
      threw = true;
    }
    Expect(threw, "Logits throws: the npu backend has no output head");
  }

  // An output head is refused at load.
  {
    bb::BackboneOptions o;
    o.output_head = true;
    std::string err;
    auto b = npu::CreateNpuBackbone(dir.string(), o, std::make_unique<ExactGemm>(), &err);
    Expect(b == nullptr && err.find("no output head") != std::string::npos,
           "asking the npu backend for an output head fails: " + err);
  }

  // Per-forward format routing (the counters).
  {
    auto b = Npu(dir, std::make_unique<ExactGemm>(), 2,
                 npu::NpuFormats{npu::NpuFormat::kQ8x2, npu::NpuFormat::kBfp16});
    if (!b)
      return;
    const int H = b->config().hidden;
    auto s = b->NewState(64);
    std::vector<float> h(40 * static_cast<std::size_t>(H));
    b->Forward(*s, Ids(16, 2), Range(16), h.data());
    b->Forward(*s, Ids(17, 3), Range(17), h.data());
    b->Forward(*s, Ids(1, 4), Range(1), h.data());
    const auto* c = npu::CountersOf(*b);
    Expect(c != nullptr && c->forwards[0] == 2 && c->rows[0] == 17 &&
               c->forwards[2] == 1 && c->rows[2] == 17 &&
               npu::CountersOf(*Cpu(dir, 1)) == nullptr,
           "forwards of <= 16 rows take the few-row format, longer ones the "
           "many-row format");
  }
}

// ---- 2. emulated products ------------------------------------------------------
struct Product {
  int n, k;
  std::vector<std::uint16_t> w;
  std::vector<double> wd;
};

Product MakeProduct(int n, int k, std::uint64_t seed) {
  tf::Rng r{seed};
  Product p{n, k, {}, {}};
  for (int o = 0; o < n; ++o) {
    // Rows of different magnitudes and a few outliers per row, as trained
    // weights have.
    const double scale = std::pow(2.0, (o % 7) - 4);
    for (int i = 0; i < k; ++i) {
      double v = r.Next() * scale;
      if (i % 61 == 7)
        v *= 9.0;
      p.w.push_back(tf::ToBf16(static_cast<float>(v)));
      p.wd.push_back(tf::FromBf16(p.w.back()));
    }
  }
  return p;
}

std::vector<float> MakeRows(int rows, int k, std::uint64_t seed) {
  tf::Rng r{seed};
  std::vector<float> x;
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < k; ++j)
      x.push_back(static_cast<float>(r.Next() * (j % 13 == 0 ? 20.0 : 1.0)));
  return x;
}

double Bf16Decode(std::uint16_t b) { return tf::FromBf16(b); }

void TestProducts() {
  const int n = 96, k = 1088;  // k: 34 Q8 blocks, 3 BFP chunks of 512 (padded)
  const Product p = MakeProduct(n, k, 11);
  const int rows = 19;
  const auto x = MakeRows(rows, k, 12);
  // Exact (double) products and the bound terms.
  std::vector<double> exact(static_cast<std::size_t>(rows) * n), absdot(exact.size()),
      q8bound(exact.size()), q8scale(exact.size()), bfpbound(exact.size());
  for (int r = 0; r < rows; ++r)
    for (int o = 0; o < n; ++o) {
      double s = 0, a = 0, qb = 0, fb = 0, wmax = 0, xmax = 0, wsum = 0, xsum = 0;
      for (int i = 0; i < k; ++i) {
        const double w = p.wd[static_cast<std::size_t>(o) * k + i];
        const double xi = x[static_cast<std::size_t>(r) * k + i];
        s += w * xi;
        a += std::fabs(w * xi);
        wmax = std::max(wmax, std::fabs(w));
        xmax = std::max(xmax, std::fabs(xi));
        wsum += std::fabs(w);
        xsum += std::fabs(xi);
      }
      // Per 32-block: the weight block's max times the row's |x|.
      for (int b0 = 0; b0 < k; b0 += 32) {
        double wm = 0, xs = 0;
        for (int i = b0; i < b0 + 32; ++i) {
          wm = std::max(wm, std::fabs(p.wd[static_cast<std::size_t>(o) * k + i]));
          xs += std::fabs(x[static_cast<std::size_t>(r) * k + i]);
        }
        qb += wm * xs;
      }
      // Per 8-block: |w| block max times |x| block sum plus the reverse.
      for (int b0 = 0; b0 < k; b0 += 8) {
        double wm = 0, xm = 0, ws = 0, xs = 0;
        for (int i = b0; i < b0 + 8; ++i) {
          const double w = std::fabs(p.wd[static_cast<std::size_t>(o) * k + i]);
          const double xi = std::fabs(x[static_cast<std::size_t>(r) * k + i]);
          wm = std::max(wm, w);
          xm = std::max(xm, xi);
          ws += w;
          xs += xi;
        }
        fb += wm * xs + xm * ws + 8.0 * wm * xm / 16256.0;
      }
      const std::size_t j = static_cast<std::size_t>(r) * n + o;
      exact[j] = s;
      absdot[j] = a;
      q8bound[j] = qb;
      // The int16 terms: each row value to 1/65534 of the row's largest, each
      // block scale to 1/65534 of the slice's largest (an element error of at
      // most the slice's largest |w| / 65534); the row's largest bounds both.
      q8scale[j] = (wsum * xmax + xsum * wmax) / 65534.0;
      bfpbound[j] = fb;
    }

  struct Case {
    npu::NpuFormat f;
    double worst_ratio;  // max |err| / bound
    double rel;          // max |err| / max |exact|
  };
  std::vector<Case> cases;
  for (const npu::NpuFormat f :
       {npu::NpuFormat::kQ8x1, npu::NpuFormat::kQ8x2, npu::NpuFormat::kBfp16}) {
    npu::EmulatedGemm g(3);
    const int id = g.Upload(f, n, k, p.w.data());
    std::vector<float> y(static_cast<std::size_t>(rows) * n);
    g.Run(id, x.data(), rows, y.data());
    // Row by row, and on another thread count: the same bits.
    std::vector<float> y1(y.size());
    for (int r = 0; r < rows; ++r)
      g.Run(id, x.data() + static_cast<std::size_t>(r) * k, 1,
            y1.data() + static_cast<std::size_t>(r) * n);
    npu::EmulatedGemm g5(5);
    const int id5 = g5.Upload(f, n, k, p.w.data());
    std::vector<float> y5(y.size());
    g5.Run(id5, x.data(), rows, y5.data());
    Expect(Same(y, y1) && Same(y, y5),
           std::string(npu::FormatName(f)) +
               ": row by row and on 5 threads, the same bits as 19 rows on 3");
    double worst = 0, err_max = 0, ex_max = 0;
    for (std::size_t j = 0; j < y.size(); ++j) {
      const double err = std::fabs(double(y[j]) - exact[j]);
      double bound;
      if (f == npu::NpuFormat::kQ8x1)
        // Q8_0: |w - d c| <= d/2 with d = f16(max/127) (<= max/127 * 1.001).
        bound = q8bound[j] * (1.001 / 254.0) + q8scale[j] * 1.01 + 1e-30;
      else if (f == npu::NpuFormat::kQ8x2)
        // The residual plane quantizes |w - d c| <= d/2 again (d/2/254); the
        // int16 terms count once per plane.
        bound = q8bound[j] * (1.001 / 254.0 / 254.0 * 1.02) + q8scale[j] * 2.02 + 1e-30;
      else
        // bfp16ebs8 of w and of x: half a mantissa unit of the block max
        // each (1/128 of 2^e >= max), and the bf16 accumulator rounded
        // once per 64 inputs (k/64 roundings of at most 2^-9 of |sum|).
        bound = bfpbound[j] / 128.0 * 1.01 + absdot[j] * (k / 64.0) * std::ldexp(1.0, -8) +
                1e-30;
      worst = std::max(worst, err / bound);
      err_max = std::max(err_max, err);
      ex_max = std::max(ex_max, std::fabs(exact[j]));
    }
    cases.push_back({f, worst, err_max / ex_max});
    std::printf("      %-6s max |err| %.3g (%.3g of max |y|), worst err/bound %.3f\n",
                std::string(npu::FormatName(f)).c_str(), err_max, err_max / ex_max, worst);
    Expect(worst <= 1.0, std::string(npu::FormatName(f)) +
                             ": every output within the format's error bound");
    if (f == npu::NpuFormat::kBfp16) {
      // The kernel's arithmetic on the encoder's blocks, decoded here: per
      // 64 inputs, the bf16 accumulator plus 8 exact block dots, rounded to
      // bf16 (to nearest even).
      const int kp = (k + 511) / 512 * 512;
      std::vector<float> xr(static_cast<std::size_t>(kp)), wr(static_cast<std::size_t>(kp));
      std::vector<std::uint8_t> xe(static_cast<std::size_t>(kp / 8) * 9),
          we(static_cast<std::size_t>(kp / 8) * 9);
      bool same = true;
      for (int r = 0; r < rows && same; ++r) {
        std::fill(xr.begin(), xr.end(), 0.0F);
        std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(r) * k, k, xr.begin());
        for (int b = 0; b < kp / 8; ++b)
          gufo::npu::host::EncodeBfp16Block(xr.data() + b * 8, xe.data() + b * 9);
        for (int o = 0; o < n && same; ++o) {
          std::fill(wr.begin(), wr.end(), 0.0F);
          for (int i = 0; i < k; ++i)
            wr[static_cast<std::size_t>(i)] = static_cast<float>(
                Bf16Decode(p.w[static_cast<std::size_t>(o) * k + i]));
          for (int b = 0; b < kp / 8; ++b)
            gufo::npu::host::EncodeBfp16Block(wr.data() + b * 8, we.data() + b * 9);
          std::uint16_t c = 0;
          for (int c0 = 0; c0 < kp / 64; ++c0) {
            float acc = static_cast<float>(Bf16Decode(c));
            for (int b = c0 * 8; b < c0 * 8 + 8; ++b) {
              long long d = 0;
              for (int i = 0; i < 8; ++i)
                d += static_cast<long long>(static_cast<std::int8_t>(xe[b * 9 + 1 + i])) *
                     static_cast<std::int8_t>(we[b * 9 + 1 + i]);
              acc += static_cast<float>(std::ldexp(static_cast<double>(d),
                                                   int(xe[b * 9]) + int(we[b * 9]) - 266));
            }
            c = tf::ToBf16(acc);
          }
          const float want = static_cast<float>(Bf16Decode(c));
          same = same && std::memcmp(&y[static_cast<std::size_t>(r) * n + o], &want,
                                     sizeof(float)) == 0;
          if (!same)
            std::printf("      row %d out %d: emulated %.9g, decoded %.9g\n", r, o,
                        y[static_cast<std::size_t>(r) * n + o], Bf16Decode(c));
        }
      }
      Expect(same, "bfp16: the emulation is the encoder's blocks, exact block dots "
                   "and a bf16 accumulator per 64 inputs, bit for bit");
    }
  }
  if (cases.size() == 3)
    Expect(cases[1].rel * 8 < cases[0].rel,
           "two Q8 planes are closer than one by about an order of magnitude or "
           "more (the int16 block scales bound the gain)");
}

// ---- 3. the emulated backbone ----------------------------------------------------
void TestEmulatedBackbone(const fs::path& dir) {
  auto cpu = Cpu(dir, 2);
  const auto ids = Ids(45, 9);
  const auto want = Run(*cpu, ids, 0);
  struct Row {
    const char* name;
    npu::NpuFormats f;
    double tol;
  };
  for (const Row& c : {Row{"q8x2", {npu::NpuFormat::kQ8x2, npu::NpuFormat::kQ8x2}, 5e-3},
                       Row{"q8x1", {npu::NpuFormat::kQ8x1, npu::NpuFormat::kQ8x1}, 0.25},
                       Row{"bfp16", {npu::NpuFormat::kBfp16, npu::NpuFormat::kBfp16}, 0.5}}) {
    auto b = Npu(dir, std::make_unique<npu::EmulatedGemm>(3), 3, c.f);
    if (!b) {
      Expect(false, std::string(c.name) + ": emulated backbone loads");
      continue;
    }
    const auto one = Run(*b, ids, 0);
    const double d = MaxDiff(one, want);
    std::printf("      emulated %-5s: max |hidden - cpu| %.3g over 45 rows\n", c.name, d);
    Expect(d < c.tol, std::string(c.name) + ": hidden rows near the CPU backend's");
    // Within one format a row's bits depend only on its tokens.
    const auto r1 = Run(*b, ids, 1), r16 = Run(*b, ids, 16), r9 = Run(*b, ids, 9);
    Expect(Same(r1, r16) && Same(r1, r9),
           std::string(c.name) + ": forwards of 1, 9 and 16 rows give the same bits");
    if (c.f.many == c.f.few)
      Expect(Same(one, r1), std::string(c.name) +
                                ": one 45-row forward gives the bits of 1-row forwards");
  }
  {
    // bfp16 prefill with q8x2 pushes: forwards of more than 16 rows take
    // bfp16 whatever their split.
    auto b = Npu(dir, std::make_unique<npu::EmulatedGemm>(3), 3,
                 npu::NpuFormats{npu::NpuFormat::kQ8x2, npu::NpuFormat::kBfp16});
    if (!b) {
      Expect(false, "bfp16 prefill: emulated backbone loads");
      return;
    }
    const auto one = Run(*b, ids, 0);
    const auto split = Run(*b, ids, 25);  // 25 + 20 rows: both many-row
    Expect(Same(one, split),
           "bfp16 prefill: 25 + 20-row forwards give the 45-row forward's bits");
  }
}

// ---- 4. RoPE -----------------------------------------------------------------------
void TestRope() {
  const int D = 128;
  const float theta = 1e6F;
  std::vector<float> inv(D / 2);
  for (int i = 0; i < D / 2; ++i)
    inv[static_cast<std::size_t>(i)] =
        1.0F / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(D));
  tf::Rng r{3};
  double table_diff = 0, out_diff = 0, pair_diff = 0;
  std::vector<float> a(D), b(D), c(D), cs(D / 2), sn(D / 2);
  for (int pos = 0; pos < 3072; pos += 7) {
    for (int i = 0; i < D; ++i)
      a[static_cast<std::size_t>(i)] = static_cast<float>(r.Next());
    for (int i = 0; i < D / 2; ++i) {
      const float ang = static_cast<float>(pos) * inv[static_cast<std::size_t>(i)];
      cs[static_cast<std::size_t>(i)] = std::cos(ang);
      sn[static_cast<std::size_t>(i)] = std::sin(ang);
      const double ad = double(pos) * std::pow(1e6, -double(2 * i) / D);
      table_diff = std::max(table_diff, std::fabs(double(cs[static_cast<std::size_t>(i)]) -
                                                  double(float(std::cos(ad)))));
      table_diff = std::max(table_diff, std::fabs(double(sn[static_cast<std::size_t>(i)]) -
                                                  double(float(std::sin(ad)))));
    }
    b = a;
    c = a;
    bb::cpu::Rope(b.data(), D, cs.data(), sn.data());
    gufo::npu::host::RopeNeoxRow(c.data(), 1, D, D, cs.data(), sn.data());
    pair_diff = std::max(pair_diff, MaxDiff(b, c));
    std::vector<float> g = a;
    const std::int32_t p32 = pos;
    gufo::npu::host::RopeNeox(g.data(), 1, D, 1, D, D, &p32, theta);
    out_diff = std::max(out_diff, MaxDiff(g, b));
  }
  std::printf("      RopeNeoxRow vs the CPU backend's Rope on the same tables: max "
              "|diff| %.3g (gufo's host_ops.cpp is built with -mfma)\n",
              pair_diff);
  Expect(pair_diff < 1e-6,
         "RopeNeoxRow on the CPU backend's tables: the CPU backend's rotate-half "
         "(pairing (i, i + 64)) up to fused multiply-add rounding");
  std::printf("      RopeNeox (double angles) vs the float32 table, positions < 3072: "
              "max |cos/sin diff| %.3g, max |output diff| %.3g\n",
              table_diff, out_diff);
  Expect(out_diff < 5e-3, "RopeNeox's angles differ only by float32 rounding of "
                          "position x inv_freq (the npu backend keeps the float32 table)");
}

}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() /
                        ("qwen3_guard_npu_backbone_test_" + std::to_string(::getpid()));
  tf::WriteStreamModel(root / "m", tf::MakeStreamWeights(), tf::StreamConfigJson());
  try {
    TestExact(root / "m");
    TestProducts();
    TestEmulatedBackbone(root / "m");
    TestRope();
  } catch (const std::exception& e) {
    Expect(false, std::string("unexpected exception: ") + e.what());
  }
  fs::remove_all(root);
  std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
