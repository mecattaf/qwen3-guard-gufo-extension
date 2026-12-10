// See emulated_gemm.hpp. Written for this extension from a reading of gufo
// src/platform/npu/q8_gemm.cpp, bfp_gemm.cpp, host_ops.cpp and the kernels
// kernels/q8gemm/q8gemm.cc and kernels/bfpgemm/bfpgemm.{cc,py} at 06aea4c2
// (MIT, Copyright (c) 2026 gufo contributors): the operand formats and the
// host's float expressions are repeated exactly; the bfp16ebs8 encoder is
// gufo's own (gufo::npu::host::EncodeBfp16Blocks). Built with
// -ffp-contract=off so no multiply-add is fused where gufo's q8_gemm.cpp
// (compiled without FMA) does not fuse one.
#include "src/backbone/npu/emulated_gemm.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/npu.hpp>
#include <sstream>
#include <stdexcept>

#include "src/backbone/npu/npu_backbone.hpp"
#include "src/backbone/npu/plan.hpp"
#include "src/backbone/npu/q8_quant.hpp"
#include "src/backbone/thread_pool.hpp"

namespace gufo::models::qwen3_guard::backbone::npu {
namespace {

// Outputs per pool job.
constexpr std::size_t kOutBlock = 16;

float Bf16ToF32(std::uint16_t b) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}
// Round to nearest even (the kernel's conv_even store of its accumulator;
// gufo host FloatToBf16 for finite values).
std::uint16_t F32ToBf16(float f) {
  std::uint32_t u = std::bit_cast<std::uint32_t>(f);
  if ((u & 0x7f800000u) == 0x7f800000u)
    return std::uint16_t((u >> 16) | ((u & 0xffff) ? 0x40 : 0));
  u += 0x7fffu + ((u >> 16) & 1u);
  return std::uint16_t(u >> 16);
}

// 2^e as a float (normal range), else ldexp.
float Pow2(int e) {
  if (e >= -126 && e <= 127)
    return std::bit_cast<float>(static_cast<std::uint32_t>(e + 127) << 23);
  return std::ldexp(1.0f, e);
}

// Exact int32 dot of 32 int8 weight codes and 32 int16 row codes.
inline std::int32_t Dot32(const std::int8_t* c, const std::int16_t* q) {
  std::int32_t s = 0;
  for (int i = 0; i < 32; ++i)
    s += std::int32_t(c[i]) * std::int32_t(q[i]);
  return s;
}

inline std::int32_t Dot8(const std::int8_t* a, const std::int8_t* b) {
  std::int32_t s = 0;
  for (int i = 0; i < 8; ++i)
    s += std::int32_t(a[i]) * std::int32_t(b[i]);
  return s;
}

// bfp16ebs8 of `values` (kp values, kp a multiple of 8): int8 mantissas and
// the blocks' exponent bytes, through gufo's encoder.
void EncodeBfp(const float* values, std::size_t kp, std::int8_t* mant,
               std::uint8_t* exp, std::vector<std::uint8_t>& rec) {
  const std::size_t blocks = kp / 8;
  rec.resize(blocks * 9);
  gufo::npu::host::EncodeBfp16Blocks(values, blocks, rec.data(), 9, 8);
  for (std::size_t b = 0; b < blocks; ++b) {
    exp[b] = rec[b * 9];
    std::memcpy(mant + b * 8, rec.data() + b * 9 + 1, 8);
  }
}

}  // namespace

struct EmulatedGemm::Q8 {
  int n{0}, k{0}, kp{0}, planes{1}, width{0};
  std::vector<plan::Q8Part> parts;
  // Global slice list (parts in order, slices in order): first column and
  // column count of the expanded row.
  std::vector<int> slice_begin, slice_cols;
  std::vector<std::int8_t> codes;  // [n][width]
  std::vector<std::int16_t> u;     // [n][width / 32]
  std::vector<float> top;          // [slice][n]: largest block scale / 32767
};

struct EmulatedGemm::Bfp {
  int n{0}, k{0}, kp{0};
  std::vector<std::int8_t> mant;  // [n][kp]
  std::vector<std::int32_t> exp;  // [n][kp / 8], the biased exponent byte
};

struct EmulatedGemm::Matrix {
  NpuFormat format{NpuFormat::kQ8x2};
  std::unique_ptr<Q8> q8;
  std::unique_ptr<Bfp> bfp;
};

EmulatedGemm::EmulatedGemm(int threads)
    : pool_(std::make_unique<ThreadPool>(std::max(1, threads))) {}
EmulatedGemm::~EmulatedGemm() = default;

int EmulatedGemm::Upload(NpuFormat format, int n, int k,
                         const std::uint16_t* bf16) {
  auto m = std::make_unique<Matrix>();
  m->format = format;
  if (format == NpuFormat::kBfp16) {
    auto b = std::make_unique<Bfp>();
    b->n = n;
    b->k = k;
    b->kp = (k + plan::kBfpKc - 1) / plan::kBfpKc * plan::kBfpKc;
    const std::size_t kp = static_cast<std::size_t>(b->kp);
    b->mant.assign(static_cast<std::size_t>(n) * kp, 0);
    b->exp.assign(static_cast<std::size_t>(n) * (kp / 8), 0);
    // BfpGemm::UploadBf16: bf16 -> f32 rows, zero padding past k, then
    // EncodeTile's blocks of 8 consecutive inputs of one output.
    pool_->For(static_cast<std::size_t>(n), [&](std::size_t r0, std::size_t r1) {
      std::vector<float> row(kp);
      std::vector<std::uint8_t> rec, e8(kp / 8);
      for (std::size_t r = r0; r < r1; ++r) {
        std::fill(row.begin(), row.end(), 0.0f);
        for (int c = 0; c < k; ++c)
          row[static_cast<std::size_t>(c)] =
              Bf16ToF32(bf16[r * static_cast<std::size_t>(k) + c]);
        EncodeBfp(row.data(), kp, b->mant.data() + r * kp, e8.data(), rec);
        for (std::size_t j = 0; j < kp / 8; ++j)
          b->exp[r * (kp / 8) + j] = e8[j];
      }
    });
    bytes_ += b->mant.size() + b->exp.size();  // 9 bytes per 8 values
    m->bfp = std::move(b);
  } else {
    const int planes = format == NpuFormat::kQ8x2 ? 2 : 1;
    Q8Planes w = QuantizeQ8(bf16, n, k, planes, pool_->size());
    auto q = std::make_unique<Q8>();
    q->n = n;
    q->k = k;
    q->kp = w.kp;
    q->planes = planes;
    q->width = w.Width();
    q->parts = plan::Q8Parts(n, q->width);
    for (const plan::Q8Part& p : q->parts)
      for (int s = 0; s < p.kp; ++s) {
        q->slice_begin.push_back(p.SliceBegin(s));
        q->slice_cols.push_back(p.SliceCols(s));
      }
    const std::size_t nslices = q->slice_begin.size();
    const std::size_t blocks = static_cast<std::size_t>(q->width) / 32;
    q->u.assign(static_cast<std::size_t>(n) * blocks, 0);
    q->top.assign(nslices * static_cast<std::size_t>(n), 0.0f);
    // Q8Gemm::Impl::Upload: per slice and output, the largest block scale
    // and each block scale as an int16 fraction of it.
    for (std::size_t si = 0; si < nslices; ++si) {
      const int b0 = q->slice_begin[si] / 32;
      const int nb = q->slice_cols[si] / 32;
      for (int j = 0; j < n; ++j) {
        const float* s = w.scales.data() + static_cast<std::size_t>(j) * blocks +
                         static_cast<std::size_t>(b0);
        float top = 0;
        for (int b = 0; b < nb; ++b)
          top = std::max(top, s[b]);
        if (!(top > 0))
          top = 1;
        q->top[si * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)] =
            top / 32767.0f;
        std::int16_t* u = q->u.data() + static_cast<std::size_t>(j) * blocks +
                          static_cast<std::size_t>(b0);
        for (int b = 0; b < nb; ++b)
          u[b] = std::int16_t(std::lround(s[b] / top * 32767.0f));
      }
    }
    q->codes = std::move(w.codes);
    bytes_ += q->codes.size() + q->u.size() * 2 + q->top.size() * 4;
    m->q8 = std::move(q);
  }
  matrices_.push_back(std::move(m));
  return static_cast<int>(matrices_.size()) - 1;
}

void EmulatedGemm::RunQ8(const Q8& m, const float* x, int rows, float* y) {
  std::vector<float> buf;
  const float* xs = ExpandRows(x, rows, m.k, m.kp, m.planes, buf);
  const std::size_t width = static_cast<std::size_t>(m.width);
  const std::size_t nslices = m.slice_begin.size();
  // Q8Gemm::Impl::Pack: per row and slice, int16 codes and the row scale.
  std::vector<std::int16_t> q(static_cast<std::size_t>(rows) * width, 0);
  std::vector<float> rs(static_cast<std::size_t>(rows) * nslices, 1.0f);
  for (int r = 0; r < rows; ++r) {
    for (std::size_t si = 0; si < nslices; ++si) {
      const int s0 = m.slice_begin[si], kn = m.slice_cols[si];
      const float* xi = xs + static_cast<std::size_t>(r) * width +
                        static_cast<std::size_t>(s0);
      float top = 0;
      for (int c0 = 0; c0 < kn; ++c0)
        top = std::max(top, std::fabs(xi[c0]));
      const float inv = top > 0 ? 32767.0f / top : 0.0f;
      rs[static_cast<std::size_t>(r) * nslices + si] = top > 0 ? top / 32767.0f : 1.0f;
      std::int16_t* qi = q.data() + static_cast<std::size_t>(r) * width +
                         static_cast<std::size_t>(s0);
      for (int c0 = 0; c0 < kn; ++c0) {  // round half away from zero
        const float t = xi[c0] * inv;
        qi[c0] = std::int16_t(t + (t >= 0 ? 0.5f : -0.5f));
      }
    }
  }
  const std::size_t n = static_cast<std::size_t>(m.n);
  const std::size_t blocks = width / 32;
  const std::size_t jobs = (n + kOutBlock - 1) / kOutBlock;
  pool_->For(jobs, [&](std::size_t j0, std::size_t j1) {
    for (std::size_t jb = j0; jb < j1; ++jb) {
      const std::size_t o0 = jb * kOutBlock, o1 = std::min(n, o0 + kOutBlock);
      for (std::size_t o = o0; o < o1; ++o) {
        const std::int8_t* code = m.codes.data() + o * width;
        const std::int16_t* u = m.u.data() + o * blocks;
        for (int r = 0; r < rows; ++r) {
          const std::int16_t* qr = q.data() + static_cast<std::size_t>(r) * width;
          float acc_y = 0.0f;  // Q8Gemm::Run zero-fills y, Unpack adds
          for (std::size_t si = 0; si < nslices; ++si) {
            // The cores: exact int32 block dots times u into an acc64.
            const std::size_t b0 = static_cast<std::size_t>(m.slice_begin[si]) / 32;
            const std::size_t b1 = b0 + static_cast<std::size_t>(m.slice_cols[si]) / 32;
            std::int64_t acc = 0;
            for (std::size_t b = b0; b < b1; ++b)
              acc += std::int64_t(Dot32(code + b * 32, qr + b * 32)) *
                     std::int64_t(u[b]);
            // gemm_store: floor(acc / 2^24) and acc mod 2^32, as int32.
            const std::int32_t hi = static_cast<std::int32_t>(acc >> 24);
            const std::int32_t lo = static_cast<std::int32_t>(
                static_cast<std::uint32_t>(static_cast<std::uint64_t>(acc)));
            // Unpack: the host joins them and applies the row and column
            // scales.
            const float rsv = rs[static_cast<std::size_t>(r) * nslices + si];
            const float topv = m.top[si * n + o];
            acc_y += (float(hi) * 16777216.0f + float(lo & 0xFFFFFF)) *
                     (rsv * topv);
          }
          y[static_cast<std::size_t>(r) * n + o] = acc_y;
        }
      }
    }
  });
}

void EmulatedGemm::RunBfp(const Bfp& m, const float* x, int rows, float* y) {
  const std::size_t kp = static_cast<std::size_t>(m.kp);
  const std::size_t nb = kp / 8;
  // BfpGemm::Impl::Pack: each row's blocks of 8 inputs, zero past k.
  std::vector<std::int8_t> xm(static_cast<std::size_t>(rows) * kp);
  std::vector<std::int32_t> xe(static_cast<std::size_t>(rows) * nb);
  {
    std::vector<float> row(kp);
    std::vector<std::uint8_t> rec, e8(nb);
    for (int r = 0; r < rows; ++r) {
      std::fill(row.begin(), row.end(), 0.0f);
      std::copy_n(x + static_cast<std::size_t>(r) * m.k, m.k, row.begin());
      EncodeBfp(row.data(), kp, xm.data() + static_cast<std::size_t>(r) * kp,
                e8.data(), rec);
      for (std::size_t b = 0; b < nb; ++b)
        xe[static_cast<std::size_t>(r) * nb + b] = e8[b];
    }
  }
  const std::size_t n = static_cast<std::size_t>(m.n);
  const std::size_t jobs = (n + kOutBlock - 1) / kOutBlock;
  pool_->For(jobs, [&](std::size_t j0, std::size_t j1) {
    for (std::size_t jb = j0; jb < j1; ++jb) {
      const std::size_t o0 = jb * kOutBlock, o1 = std::min(n, o0 + kOutBlock);
      for (std::size_t o = o0; o < o1; ++o) {
        const std::int8_t* wm = m.mant.data() + o * kp;
        const std::int32_t* we = m.exp.data() + o * nb;
        for (int r = 0; r < rows; ++r) {
          const std::int8_t* am = xm.data() + static_cast<std::size_t>(r) * kp;
          const std::int32_t* ae = xe.data() + static_cast<std::size_t>(r) * nb;
          std::uint16_t c = 0;  // the zeroed bf16 C tile
          for (std::size_t k0 = 0; k0 < nb; k0 += 8) {  // one kernel call: 64 inputs
            float acc = Bf16ToF32(c);
            for (std::size_t b = k0; b < k0 + 8; ++b) {
              const std::int32_t d = Dot8(am + b * 8, wm + b * 8);
              if (d != 0)
                acc += float(d) * Pow2(ae[b] + we[b] - 266);
            }
            c = F32ToBf16(acc);
          }
          y[static_cast<std::size_t>(r) * n + o] = Bf16ToF32(c);
        }
      }
    }
  });
}

void EmulatedGemm::Run(int id, const float* x, int rows, float* y) {
  if (id < 0 || static_cast<std::size_t>(id) >= matrices_.size())
    throw std::invalid_argument("emulated NPU product: unknown matrix");
  if (rows <= 0)
    return;
  const Matrix& m = *matrices_[static_cast<std::size_t>(id)];
  ++products_[static_cast<int>(m.format)];
  if (m.bfp)
    RunBfp(*m.bfp, x, rows, y);
  else
    RunQ8(*m.q8, x, rows, y);
}

std::size_t EmulatedGemm::WeightBytes() const { return bytes_; }

std::string EmulatedGemm::Describe() const {
  std::ostringstream d;
  d << "emulated NPU products (gufo Q8Gemm/BfpGemm formats on the CPU, "
    << pool_->size() << " threads)";
  return d.str();
}

long long EmulatedGemm::Products(NpuFormat format) const {
  return products_[static_cast<int>(format)];
}

std::unique_ptr<Backbone> CreateEmulatedNpuBackbone(
    const std::string& dir, const BackboneOptions& options, std::string* err) {
  int threads = options.threads;
  if (threads <= 0)
    threads = 16;
  return CreateNpuBackbone(dir, options, std::make_unique<EmulatedGemm>(threads),
                           err);
}

}  // namespace gufo::models::qwen3_guard::backbone::npu
