// The sized GPU backend's engine; see engine.hpp.
//
// Written for this extension. IsDeviceLoss, the DeviceError / check macro
// pattern and the DevBuf holder follow gufo src/models/qwen3_reranker/
// engine.cpp at 06aea4c2 (MIT, gufo contributors; here
// src/backbone/hip/engine.cpp), as does the pitched 2-D upload of each weight
// matrix. The layer is the CPU backend's (cpu_backbone.cpp), operation by
// operation, with the projections on the donor's k::Gemm.
#include "src/backbone/hipx/engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/backbone/hip/kernels.hpp"
#include "src/backbone/hipx/ops.hpp"
#include "src/backbone/hipx/plan.hpp"
#include "src/backbone/weight_set.hpp"

namespace gufo::models::qwen3_guard::backbone::hipx {
namespace {

namespace hk = gufo::models::qwen3_guard::backbone::hip::k;

// Rows per Logits() pass (bounds its device buffers at the whole vocabulary).
constexpr int kLogitRows = 128;

// HIP errors that leave the device or its context unusable (the donor's
// list). Reported as kDeviceLost; every other HIP error is kFailed.
bool IsDeviceLoss(hipError_t e) {
  switch (e) {
    case hipErrorNoDevice:
    case hipErrorDeinitialized:
    case hipErrorECCNotCorrectable:
    case hipErrorIllegalAddress:
    case hipErrorLaunchFailure:
    case hipErrorLaunchTimeOut:
    case hipErrorAssert:
    case hipErrorContextIsDestroyed:
      return true;
    default:
      return false;
  }
}

struct DeviceError : std::runtime_error {
  DeviceError(const std::string& what, bool lost_device)
      : std::runtime_error(what), lost(lost_device) {}
  bool lost;
};

#define HIPX_CHECK(expr)                                                   \
  do {                                                                     \
    const hipError_t e_ = (expr);                                          \
    if (e_ != hipSuccess) {                                                \
      throw DeviceError(std::string(#expr) + ": " + hipGetErrorString(e_), \
                        IsDeviceLoss(e_));                                 \
    }                                                                      \
  } while (0)

template<typename T>
struct DevBuf {
  T* p{nullptr};
  std::size_t n{0};
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), n(o.n) {
    o.p = nullptr;
    o.n = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      Free();
      p = o.p;
      n = o.n;
      o.p = nullptr;
      o.n = 0;
    }
    return *this;
  }
  ~DevBuf() { Free(); }
  void Free() {
    if (p != nullptr)
      (void)hipFree(p);
    p = nullptr;
    n = 0;
  }
  // Grows to at least `count` elements (contents not kept); returns the
  // bytes added.
  std::size_t Reserve(std::size_t count) {
    if (count <= n)
      return 0;
    const std::size_t before = n;
    Free();
    HIPX_CHECK(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)));
    n = count;
    return (count - before) * sizeof(T);
  }
};

}  // namespace

struct Engine::Impl {
  Config cfg;
  Shape s;
  EngineOptions opts;
  HeadChoice head;
  hipStream_t stream{nullptr};

  struct LayerW {
    DevBuf<std::uint16_t> in_norm, post_norm, q_norm, k_norm, qkv, o, gate_up,
        down;
  };
  std::vector<LayerW> layers;
  DevBuf<std::uint16_t> embed, final_norm, lm_head;
  const std::uint16_t* head_w{nullptr};  // embed, lm_head or none
  DevBuf<float> inv_freq;

  // Workspace (CountWorkspace).
  DevBuf<std::int32_t> d_ids, d_start, d_pos, d_keep, d_head_ids;
  DevBuf<float> resid, big, d_hidden, d_logits;
  DevBuf<std::uint16_t> xn, ctx, act;
  // Logits(): host hidden rows in, logits out.
  DevBuf<float> lg_in, lg_out;
  DevBuf<std::int32_t> lg_ids;

  std::size_t weight_bytes{0};
  std::size_t device_bytes{0};
  int peak_rows{0};

  ~Impl() {
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  template<typename T>
  void Grow(DevBuf<T>& b, std::size_t count) {
    device_bytes += b.Reserve(count);
  }
  DevBuf<std::uint16_t>& Buffer(Buf b, int layer);
  void Load(WeightSet& ws);
  Status Forward(std::span<const SeqInput> batch,
                 std::span<const std::int32_t> head_ids, float* hidden,
                 float* head_logits, const std::function<bool()>& cancelled);
};

DevBuf<std::uint16_t>& Engine::Impl::Buffer(Buf b, int layer) {
  switch (b) {
    case Buf::kEmbed:
      return embed;
    case Buf::kFinalNorm:
      return final_norm;
    case Buf::kHead:
      return lm_head;
    default:
      break;
  }
  LayerW& w = layers.at(static_cast<std::size_t>(layer));
  switch (b) {
    case Buf::kInNorm:
      return w.in_norm;
    case Buf::kPostNorm:
      return w.post_norm;
    case Buf::kQNorm:
      return w.q_norm;
    case Buf::kKNorm:
      return w.k_norm;
    case Buf::kQkv:
      return w.qkv;
    case Buf::kO:
      return w.o;
    case Buf::kGateUp:
      return w.gate_up;
    case Buf::kDown:
      return w.down;
    default:
      break;
  }
  throw std::logic_error("unknown weight buffer");
}

void Engine::Impl::Load(WeightSet& ws) {
  const WeightPlan plan = PlanWeights(s, head);
  layers.resize(static_cast<std::size_t>(s.layers));
  for (const BufferPlan& b : plan.buffers) {
    DevBuf<std::uint16_t>& dst = Buffer(b.buf, b.layer);
    device_bytes += dst.Reserve(b.Elements());
    if (b.pitched)
      HIPX_CHECK(hipMemset(dst.p, 0, b.Elements() * 2));
  }
  // One tensor in host memory at a time (an 8B checkpoint's largest is the
  // 1.2 GB embedding).
  for (const CopyPlan& c : plan.copies) {
    const std::vector<std::uint16_t> host = ws.ReadBf16(c.tensor, c.shape);
    if (host.size() != c.rows * c.cols)
      throw std::runtime_error("unexpected element count for " + c.tensor);
    DevBuf<std::uint16_t>& dst = Buffer(c.buf, c.layer);
    std::uint16_t* at = dst.p + c.row0 * c.ld;
    if (c.ld == c.cols) {
      HIPX_CHECK(hipMemcpy(at, host.data(), host.size() * 2,
                           hipMemcpyHostToDevice));
    } else {
      HIPX_CHECK(hipMemcpy2D(at, c.ld * 2, host.data(), c.cols * 2, c.cols * 2,
                             c.rows, hipMemcpyHostToDevice));
    }
    // A copy from pageable memory may return before the host buffer is
    // consumed (the donor's note on the 2-D copy); `host` goes out of scope.
    HIPX_CHECK(hipDeviceSynchronize());
  }
  const std::vector<float> inv = InvFreq(s);
  device_bytes += inv_freq.Reserve(inv.size());
  HIPX_CHECK(hipMemcpy(inv_freq.p, inv.data(), inv.size() * sizeof(float),
                       hipMemcpyHostToDevice));
  head_w = head.kind == HeadKind::kStored
               ? lm_head.p
               : (head.kind == HeadKind::kEmbedding ? embed.p : nullptr);
  weight_bytes = device_bytes;
}

Status Engine::Impl::Forward(std::span<const SeqInput> batch,
                             std::span<const std::int32_t> head_ids,
                             float* hidden, float* head_logits,
                             const std::function<bool()>& cancelled) {
  std::vector<SeqRows> spec(batch.size());
  std::size_t total = 0;
  for (std::size_t i = 0; i < batch.size(); ++i) {
    spec[i].len = batch[i].ids.size();
    spec[i].keep.assign(batch[i].keep.begin(), batch[i].keep.end());
    total += batch[i].ids.size();
  }
  const RowLayout lay = PlanRows(spec);
  const int T = lay.rows;
  const int R = static_cast<int>(lay.keep_row.size());
  const int NH = static_cast<int>(head_ids.size());
  std::vector<std::int32_t> ids;
  ids.reserve(total);
  for (const SeqInput& q : batch)
    ids.insert(ids.end(), q.ids.begin(), q.ids.end());

  const Workspace w = CountWorkspace(s, T, R, NH);
  Grow(d_ids, w.ids);
  Grow(d_start, w.seq_start);
  Grow(d_pos, w.pos);
  Grow(d_keep, w.keep);
  Grow(resid, w.resid);
  Grow(big, w.big);
  Grow(d_hidden, w.hidden);
  Grow(d_logits, w.logits);
  Grow(xn, w.xn);
  Grow(ctx, w.ctx);
  Grow(act, w.act);
  peak_rows = std::max(peak_rows, T);
  auto up = [&](auto& dev, const auto& host) {
    if (!host.empty())
      HIPX_CHECK(hipMemcpyAsync(dev.p, host.data(),
                                host.size() * sizeof(host[0]),
                                hipMemcpyHostToDevice, stream));
  };
  up(d_ids, ids);
  up(d_start, lay.seq_start);
  up(d_pos, lay.pos);
  up(d_keep, lay.keep_row);

  const int H = s.hidden, I = s.inter, QW = s.QWidth(), QKV = s.QkvWidth();
  const int LH = s.LdH(), LQ = s.LdQ(), LI = s.LdI();
  ops::EmbedGather(embed.p, d_ids.p, T, H, resid.p, stream);
  for (int l = 0; l < s.layers; ++l) {
    if (cancelled) {
      HIPX_CHECK(hipStreamSynchronize(stream));
      if (cancelled())
        return Status::kCancelled;
    }
    LayerW& lw = layers[static_cast<std::size_t>(l)];
    // Attention block: x = rmsnorm(resid); q|k|v = x Wqkv^T; q/k norm and
    // RoPE; causal GQA attention; resid += ctx Wo^T.
    ops::RmsNormBf16(resid.p, T, H, lw.in_norm.p, s.eps, xn.p, LH, stream);
    hk::Gemm(lw.qkv.p, xn.p, big.p, T, QKV, H, LH, LH, QKV, stream);
    ops::QkNormRope(big.p, QKV, T, s.heads, s.kv_heads, lw.q_norm.p,
                    lw.k_norm.p, d_pos.p, inv_freq.p, s.eps, stream);
    ops::Attention(big.p, QKV, T, s.heads, s.kv_heads, d_start.p, d_pos.p,
                   ctx.p, LQ, stream);
    hk::Gemm(lw.o.p, ctx.p, big.p, T, H, QW, LQ, LQ, H, stream);
    ops::AddRows(resid.p, big.p, T, H, stream);
    // MLP block: x = rmsnorm(resid); gate|up = x Wgu^T; silu(gate) * up;
    // resid += act Wdown^T.
    ops::RmsNormBf16(resid.p, T, H, lw.post_norm.p, s.eps, xn.p, LH, stream);
    hk::Gemm(lw.gate_up.p, xn.p, big.p, T, 2 * I, H, LH, LH, 2 * I, stream);
    ops::SiluMul(big.p, T, I, act.p, LI, stream);
    hk::Gemm(lw.down.p, act.p, big.p, T, H, I, LI, LI, H, stream);
    ops::AddRows(resid.p, big.p, T, H, stream);
    // A failed launch of this layer (kernels launch asynchronously), read
    // and cleared so the next request does not inherit it.
    HIPX_CHECK(hipGetLastError());
  }
  ops::FinalNorm(resid.p, d_keep.p, R, H, final_norm.p, s.eps, d_hidden.p,
                 stream);
  if (NH > 0)
    ops::HeadRows(d_hidden.p, R, H, head_w, d_head_ids.p, NH, d_logits.p,
                  stream);
  if (hidden != nullptr && R > 0)
    HIPX_CHECK(hipMemcpyAsync(
        hidden, d_hidden.p,
        static_cast<std::size_t>(R) * static_cast<std::size_t>(H) * 4,
        hipMemcpyDeviceToHost, stream));
  if (NH > 0 && R > 0)
    HIPX_CHECK(hipMemcpyAsync(
        head_logits, d_logits.p,
        static_cast<std::size_t>(R) * static_cast<std::size_t>(NH) * 4,
        hipMemcpyDeviceToHost, stream));
  HIPX_CHECK(hipStreamSynchronize(stream));
  HIPX_CHECK(hipGetLastError());
  return Status::kOk;
}

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Create(const std::string& dir,
                                       const EngineOptions& opts,
                                       std::string* err) {
  auto fail = [&](const std::string& m) -> std::unique_ptr<Engine> {
    if (err != nullptr)
      *err = m;
    return nullptr;
  };
  try {
    auto impl = std::make_unique<Impl>();
    impl->opts = opts;
    if (opts.max_rows < 1)
      return fail("max_rows must be at least 1");
    if (!ReadConfig(dir, &impl->cfg, err))
      return nullptr;
    std::string why;
    if (!MakeShape(impl->cfg, &impl->s, &why))
      return fail(why);
    auto ws = WeightSet::Open(dir, err);
    if (!ws)
      return nullptr;
    if (!ChooseHead(impl->s, opts.output_head, ws->Has("lm_head.weight"),
                    opts.prefer_stored_lm_head, &impl->head, &why))
      return fail(why);
    int dev = 0;
    HIPX_CHECK(hipGetDevice(&dev));
    hipDeviceProp_t prop{};
    HIPX_CHECK(hipGetDeviceProperties(&prop, dev));
    if (std::string_view(prop.gcnArchName).substr(0, 7) != "gfx1151")
      return fail("the sized hip backend runs on gfx1151 only; device " +
                  std::to_string(dev) + " is " +
                  std::string(prop.gcnArchName));
    HIPX_CHECK(hipStreamCreate(&impl->stream));
    impl->Load(*ws);
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

Status Engine::Run(std::span<const SeqInput> seqs,
                   std::span<const std::int32_t> head_ids, float* hidden,
                   float* head_logits, const std::function<bool()>& cancelled,
                   std::string* err) {
  Impl& m = *impl_;
  auto invalid = [&](const std::string& what) {
    if (err != nullptr)
      *err = what;
    return Status::kInvalid;
  };
  try {
    for (std::size_t i = 0; i < seqs.size(); ++i) {
      const SeqInput& q = seqs[i];
      if (q.ids.empty())
        return invalid("sequence " + std::to_string(i) + " is empty");
      for (const std::int32_t id : q.ids)
        if (id < 0 || id >= m.s.vocab)
          return invalid("token id " + std::to_string(id) +
                         " out of range in sequence " + std::to_string(i));
      for (std::size_t k = 0; k < q.keep.size(); ++k)
        if (q.keep[k] < 0 ||
            static_cast<std::size_t>(q.keep[k]) >= q.ids.size() ||
            (k > 0 && q.keep[k] <= q.keep[k - 1]))
          return invalid("sequence " + std::to_string(i) +
                         ": kept rows must be ascending positions of it");
    }
    if (!head_ids.empty()) {
      if (m.head_w == nullptr)
        return invalid("head ids need the output projection");
      for (const std::int32_t id : head_ids)
        if (id < 0 || id >= m.s.vocab)
          return invalid("head id " + std::to_string(id) +
                         " is outside the vocabulary");
      m.Grow(m.d_head_ids, head_ids.size());
      HIPX_CHECK(hipMemcpyAsync(m.d_head_ids.p, head_ids.data(),
                                head_ids.size() * sizeof(std::int32_t),
                                hipMemcpyHostToDevice, m.stream));
    }
    // A sequence with no kept rows has nothing to read and no state to
    // update here: it is not run.
    std::vector<SeqInput> live;
    std::vector<SeqRows> lens;
    for (const SeqInput& q : seqs) {
      if (q.keep.empty())
        continue;
      live.push_back(q);
      lens.push_back({q.ids.size(), {}});
    }
    const std::span<const SeqInput> all(live);
    const std::size_t H = static_cast<std::size_t>(m.s.hidden);
    const std::size_t NH = head_ids.size();
    std::size_t done = 0;  // kept rows written so far
    for (const auto& [i, j] : PlanForwards(
             lens, static_cast<std::size_t>(m.opts.max_rows))) {
      std::size_t kept = 0;
      for (std::size_t q = i; q < j; ++q)
        kept += live[q].keep.size();
      const Status st = m.Forward(
          all.subspan(i, j - i), head_ids,
          hidden != nullptr ? hidden + done * H : nullptr,
          NH > 0 ? head_logits + done * NH : nullptr, cancelled);
      if (st != Status::kOk)
        return st;
      done += kept;
    }
    return Status::kOk;
  } catch (const DeviceError& e) {
    if (err != nullptr)
      *err = e.what();
    return e.lost ? Status::kDeviceLost : Status::kFailed;
  } catch (const std::invalid_argument& e) {
    return invalid(e.what());
  } catch (const std::exception& e) {
    if (err != nullptr)
      *err = e.what();
    return Status::kFailed;
  }
}

Status Engine::Logits(const float* hidden, int rows,
                      std::span<const std::int32_t> ids, float* out,
                      std::string* err) {
  Impl& m = *impl_;
  try {
    if (m.head_w == nullptr) {
      if (err != nullptr)
        *err = "this engine was created without the output projection";
      return Status::kInvalid;
    }
    if (rows <= 0)
      return Status::kOk;
    for (const std::int32_t id : ids) {
      if (id < 0 || id >= m.s.vocab) {
        if (err != nullptr)
          *err = "vocabulary id " + std::to_string(id) + " out of range";
        return Status::kInvalid;
      }
    }
    const std::size_t H = static_cast<std::size_t>(m.s.hidden);
    const std::size_t n =
        ids.empty() ? static_cast<std::size_t>(m.s.vocab) : ids.size();
    const std::size_t chunk = static_cast<std::size_t>(std::min(rows, kLogitRows));
    m.Grow(m.lg_in, chunk * H);
    m.Grow(m.lg_out, chunk * n);
    const std::int32_t* d_ids = nullptr;
    if (!ids.empty()) {
      m.Grow(m.lg_ids, n);
      HIPX_CHECK(hipMemcpyAsync(m.lg_ids.p, ids.data(), n * 4,
                                hipMemcpyHostToDevice, m.stream));
      d_ids = m.lg_ids.p;
    }
    for (int r0 = 0; r0 < rows; r0 += kLogitRows) {
      const int rn = std::min(kLogitRows, rows - r0);
      const std::size_t srn = static_cast<std::size_t>(rn);
      HIPX_CHECK(hipMemcpyAsync(m.lg_in.p,
                                hidden + static_cast<std::size_t>(r0) * H,
                                srn * H * 4, hipMemcpyHostToDevice, m.stream));
      ops::HeadRows(m.lg_in.p, rn, m.s.hidden, m.head_w, d_ids,
                    static_cast<int>(n), m.lg_out.p, m.stream);
      HIPX_CHECK(hipMemcpyAsync(out + static_cast<std::size_t>(r0) * n,
                                m.lg_out.p, srn * n * 4,
                                hipMemcpyDeviceToHost, m.stream));
      HIPX_CHECK(hipStreamSynchronize(m.stream));
      HIPX_CHECK(hipGetLastError());
    }
    return Status::kOk;
  } catch (const DeviceError& e) {
    if (err != nullptr)
      *err = e.what();
    return e.lost ? Status::kDeviceLost : Status::kFailed;
  } catch (const std::exception& e) {
    if (err != nullptr)
      *err = e.what();
    return Status::kFailed;
  }
}

const Config& Engine::config() const {
  return impl_->cfg;
}
const Shape& Engine::shape() const {
  return impl_->s;
}
bool Engine::HasOutputHead() const {
  return impl_->head_w != nullptr;
}
const std::string& Engine::OutputHeadName() const {
  return impl_->head.describe;
}
std::size_t Engine::WeightBytes() const {
  return impl_->weight_bytes;
}
std::size_t Engine::DeviceBytes() const {
  return impl_->device_bytes;
}
int Engine::PeakRows() const {
  return impl_->peak_rows;
}

}  // namespace gufo::models::qwen3_guard::backbone::hipx
