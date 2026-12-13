// The HIP engine of the backbone (engine.hpp).
//
// Adapted from gufo src/models/qwen3_reranker/engine.cpp at 06aea4c2 (v0.41.0,
// MIT, Copyright (c) 2026 gufo contributors; see THIRD_PARTY_NOTICES.md). The
// device buffers, the error and device-loss mapping, the layer loop with its
// fused GEMMs, packed attention and last-layer trim, the shared prefix and the
// micro-batching are the donor's. Changed: the readout (FinalNorm + HeadRows
// over head_ids, at the last keep_last rows), the boundary from prefixes, the
// output projection choice and lm_head.weight, the host planning moved into
// plan.cpp (PlanWeights, PlanForward, PlanMicroBatches, CountActivations) and
// called from here, the backbone's Config, and Logits(). UPSTREAM.md lists
// every change.
#include "src/backbone/hip/engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/safetensors.hpp>
#include <stdexcept>

#include "src/backbone/hip/kernels.hpp"
#include "src/backbone/hip/plan.hpp"

namespace gufo::models::qwen3_guard::backbone::hip {
namespace {

// The row pitches kLdH, kLdQ and kLdI live in plan.hpp.

// HIP errors that leave the device or its context unusable (sticky faults,
// device gone). The runner reports them as kDeviceLost so the host marks the
// service lost; every other HIP error is an ordinary kFailed.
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

#define QRR_HIP(expr)                                                      \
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
  void Alloc(std::size_t count) {
    if (count <= n)
      return;
    Free();
    QRR_HIP(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)));
    n = count;
  }
};

}  // namespace

struct Engine::Impl {
  Config cfg;
  EngineOptions opts;
  OutputHead head;
  hipStream_t stream{nullptr};

  struct LayerW {
    DevBuf<std::uint16_t> in_norm, post_norm, q_norm, k_norm, wqkv, wo, wgu,
        wdown;
  };
  std::vector<LayerW> layers;
  DevBuf<std::uint16_t> embed, final_norm, lm_head;
  const std::uint16_t* head_w{nullptr};  // embed or lm_head
  DevBuf<float> inv_freq;
  DevBuf<std::int32_t> d_head_ids;

  // activations
  DevBuf<std::int32_t> d_ncnt, d_ids, d_pos, d_keep, d_tilepos;
  DevBuf<float> resid, wide, obuf;
  // Attention plan tables: the full plan (every layer but a trimmed last one)
  // and the trimmed last layer's plan.
  DevBuf<std::uint32_t> d_tiles, d_tiles2;
  DevBuf<std::int32_t> d_qrs, d_qrs2, d_zeros, d_rso, d_rs, d_rso2, d_rs2;
  DevBuf<std::uint16_t> kf, vf,
      qf;  // key/value/query fragment-layout buffers (one layer)
  DevBuf<std::uint16_t> xn, xq, ctx, hbuf;
  DevBuf<float> d_hidden, d_logits;
  // Logits(): host hidden rows in, logits out.
  DevBuf<float> lg_in, lg_out;
  DevBuf<std::int32_t> lg_ids;

  std::map<std::string, double> profile;
  std::vector<std::pair<const char*, hipEvent_t>> marks;
  std::vector<hipEvent_t> event_pool;
  std::size_t weight_bytes{0};
  std::size_t device_bytes{0};

  hipEvent_t NewEvent() {
    hipEvent_t e;
    QRR_HIP(hipEventCreate(&e));
    event_pool.push_back(e);
    return e;
  }
  void Mark(const char* name) {
    if (!opts.profile)
      return;
    hipEvent_t e = NewEvent();
    QRR_HIP(hipEventRecord(e, stream));
    marks.emplace_back(name, e);
  }
  void FlushMarks() {
    if (!opts.profile || marks.empty()) {
      return;
    }
    QRR_HIP(hipEventSynchronize(marks.back().second));
    for (std::size_t i = 1; i < marks.size(); ++i) {
      float ms = 0;
      QRR_HIP(hipEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
      profile[marks[i].first] += ms;
    }
    marks.clear();
    for (auto e : event_pool)
      (void)hipEventDestroy(e);
    event_pool.clear();
  }

  ~Impl() {
    for (auto e : event_pool)
      (void)hipEventDestroy(e);
    if (stream)
      (void)hipStreamDestroy(stream);
  }

  std::size_t BoundaryOf(const std::vector<std::int32_t>& ids) const {
    return hip::BoundaryOf(ids, opts.boundary_prefixes);
  }
  template<typename T>
  void Grow(DevBuf<T>& buf, std::size_t n) {
    const std::size_t before = buf.n;
    buf.Alloc(n);
    device_bytes += (buf.n - before) * sizeof(T);
  }
  DevBuf<std::uint16_t>& Buffer(WeightBuffer b, int layer);
  void LoadWeights(const std::string& dir);
  void Upload(DevBuf<std::uint16_t>& dst, std::size_t offset_elems,
              const char* src, std::size_t elems);
  // rows x cols matrix into dst at row `row0`, row pitch ld (elements).
  void UploadRows(DevBuf<std::uint16_t>& dst, std::size_t row0, std::size_t ld,
                  const char* src, std::size_t rows, std::size_t cols);
  void Capacity(int tokens, int kept, const k::AttnPlan& full,
                const k::AttnPlan& trim);
  Status Forward(const std::vector<const std::vector<std::int32_t>*>& batch,
                 int keep_last, const std::function<bool()>& cancelled,
                 float* head_logits, float* hidden, std::string* err,
                 int shared);
};

void Engine::Impl::Upload(DevBuf<std::uint16_t>& dst, std::size_t offset_elems,
                          const char* src, std::size_t elems) {
  QRR_HIP(
      hipMemcpy(dst.p + offset_elems, src, elems * 2, hipMemcpyHostToDevice));
}

void Engine::Impl::UploadRows(DevBuf<std::uint16_t>& dst, std::size_t row0,
                              std::size_t ld, const char* src, std::size_t rows,
                              std::size_t cols) {
  QRR_HIP(hipMemcpy2D(dst.p + row0 * ld, ld * 2, src, cols * 2, cols * 2, rows,
                      hipMemcpyHostToDevice));
  QRR_HIP(hipDeviceSynchronize());  // the 2-D copy of pageable memory may
                                    // return before the host buffer is consumed
}

DevBuf<std::uint16_t>& Engine::Impl::Buffer(WeightBuffer b, int layer) {
  switch (b) {
    case WeightBuffer::kEmbed:
      return embed;
    case WeightBuffer::kFinalNorm:
      return final_norm;
    case WeightBuffer::kHead:
      return lm_head;
    default:
      break;
  }
  LayerW& w = layers.at(static_cast<std::size_t>(layer));
  switch (b) {
    case WeightBuffer::kInNorm:
      return w.in_norm;
    case WeightBuffer::kPostNorm:
      return w.post_norm;
    case WeightBuffer::kQNorm:
      return w.q_norm;
    case WeightBuffer::kKNorm:
      return w.k_norm;
    case WeightBuffer::kQkv:
      return w.wqkv;
    case WeightBuffer::kO:
      return w.wo;
    case WeightBuffer::kGateUp:
      return w.wgu;
    case WeightBuffer::kDown:
      return w.wdown;
    default:
      break;
  }
  throw std::logic_error("unknown weight buffer");
}

void Engine::Impl::LoadWeights(const std::string& dir) {
  const std::string path = dir + "/model.safetensors";
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  // The core reader checks the header (types, shapes, extents, tiling); the
  // tensor bytes are read from the file below.
  const std::uint64_t file_size = std::filesystem::file_size(path);
  std::array<std::byte, safetensors::kLengthBytes> prefix{};
  f.read(reinterpret_cast<char*>(prefix.data()),
         static_cast<std::streamsize>(prefix.size()));
  if (!f)
    throw std::runtime_error("cannot read " + path);
  const std::uint64_t hlen = safetensors::HeaderLength(prefix, file_size);
  std::vector<std::byte> header_bytes(static_cast<std::size_t>(hlen));
  f.read(reinterpret_cast<char*>(header_bytes.data()),
         static_cast<std::streamsize>(hlen));
  if (!f)
    throw std::runtime_error("cannot read the header of " + path);
  const safetensors::Header header =
      safetensors::ParseHeader(header_bytes, file_size);
  const std::uint64_t base = header.payload_offset;

  struct Info {
    std::uint64_t b{0}, e{0};
    std::vector<std::uint64_t> shape;
  };
  std::map<std::string, Info> tensors;
  for (const safetensors::Tensor& t : header.tensors) {
    if (t.dtype != safetensors::Dtype::kBF16)
      throw std::runtime_error("tensor " + t.name + " is not BF16");
    tensors[t.name] = Info{t.begin, t.end, t.shape};
  }
  std::vector<char> staging;
  auto read = [&](const std::string& name,
                  const std::vector<std::uint64_t>& shape,
                  std::size_t* elems) -> const char* {
    auto it = tensors.find(name);
    if (it == tensors.end())
      throw std::runtime_error("missing tensor " + name);
    if (it->second.shape != shape)
      throw std::runtime_error("unexpected shape for " + name);
    const std::uint64_t n = it->second.e - it->second.b;
    staging.resize(n);
    f.seekg(static_cast<std::streamoff>(base + it->second.b));
    f.read(staging.data(), static_cast<std::streamsize>(n));
    if (!f)
      throw std::runtime_error("short read for " + name);
    *elems = n / 2;
    return staging.data();
  };
  // Which matrix the logits read (plan.hpp, ChooseOutputHead), then the
  // donor's tensors, stacking and pitches as a plan (plan.cpp, PlanWeights).
  std::string why;
  if (!ChooseOutputHead(cfg, tensors.count("lm_head.weight") > 0,
                        opts.prefer_stored_lm_head, &head, &why))
    throw std::runtime_error(why);
  if (!opts.output_head) {
    head.stored = false;
    head.describe = "none";
  }
  const WeightPlan plan = PlanWeights(cfg, head);
  layers.resize(static_cast<std::size_t>(cfg.layers));
  for (const WeightBufferSize& b : plan.buffers) {
    DevBuf<std::uint16_t>& dst = Buffer(b.buffer, b.layer);
    dst.Alloc(b.elements);
    if (b.pitched)
      QRR_HIP(hipMemset(dst.p, 0, b.elements * 2));
    device_bytes += b.elements * 2;
  }
  for (const WeightCopy& c : plan.copies) {
    std::size_t e = 0;
    const char* src = read(c.tensor, c.shape, &e);
    DevBuf<std::uint16_t>& dst = Buffer(c.buffer, c.layer);
    if (c.row0 == 0 && c.ld == c.cols)
      Upload(dst, 0, src, e);
    else
      UploadRows(dst, c.row0, c.ld, src, c.rows, c.cols);
  }
  head_w = head.stored ? lm_head.p : embed.p;
  std::vector<float> inv(static_cast<std::size_t>(cfg.head_dim / 2));
  for (int i = 0; i < cfg.head_dim / 2; ++i) {
    inv[static_cast<std::size_t>(i)] = static_cast<float>(std::pow(
        cfg.rope_theta, -(2.0 * i) / static_cast<double>(cfg.head_dim)));
  }
  inv_freq.Alloc(inv.size());
  QRR_HIP(
      hipMemcpy(inv_freq.p, inv.data(), inv.size() * 4, hipMemcpyHostToDevice));
  device_bytes += inv.size() * 4;
  weight_bytes = device_bytes;
}

void Engine::Impl::Capacity(int T, int R, const k::AttnPlan& full,
                            const k::AttnPlan& trim) {
  const ActivationCounts c = CountActivations(
      T, R, full, trim, static_cast<int>(opts.head_ids.size()));
  Grow(d_ncnt, c.ncnt);
  Grow(d_ids, c.ids);
  Grow(d_pos, c.pos);
  Grow(d_keep, c.keep);
  Grow(d_tilepos, c.tilepos);
  Grow(resid, c.resid);
  Grow(wide, c.wide);
  Grow(obuf, c.obuf);
  Grow(d_zeros, c.zeros);
  Grow(d_qrs2, c.qrs2);
  Grow(d_tiles, c.tiles);
  Grow(d_tiles2, c.tiles2);
  Grow(d_qrs, c.qrs);
  Grow(d_rso, c.rso);
  Grow(d_rs, c.rs);
  Grow(d_rso2, c.rso2);
  Grow(d_rs2, c.rs2);
  Grow(kf, c.kf);
  Grow(vf, c.vf);
  Grow(qf, c.qf);
  Grow(xn, c.xn);
  Grow(xq, c.xq);
  Grow(ctx, c.ctx);
  Grow(hbuf, c.hbuf);
  Grow(d_hidden, c.hidden);
  Grow(d_logits, c.logits);
}

Status Engine::Impl::Forward(
    const std::vector<const std::vector<std::int32_t>*>& batch, int keep_last,
    const std::function<bool()>& cancelled, float* head_logits, float* hidden,
    std::string* err, int shared) {
  // Packed layout: [shared prefix rows (once)] [seq 0 rest] [seq 1 rest] ...,
  // the kept rows (the last keep_last of each sequence), and the attention
  // sequences of the full and the trimmed plan (plan.cpp, PlanForward; the
  // donor's loop, one trimmed query per kept row). Canonical tiling: a
  // sequence with boundary B is two sequences, positions [0, B) and [B, n),
  // in the packed layout of the shared mode too, so the tile table of a prefix
  // row is the same with or without sharing.
  std::vector<SeqShape> shapes;
  shapes.reserve(batch.size());
  for (const auto* s : batch)
    shapes.push_back({s->size(), BoundaryOf(*s)});
  const ForwardLayout lay =
      PlanForward(shapes, shared, keep_last, opts.last_layer_trim);
  const int T = lay.rows;
  const int R = static_cast<int>(lay.keep_row.size());
  const int NH = static_cast<int>(opts.head_ids.size());
  std::vector<std::int32_t> ids(static_cast<std::size_t>(T));
  for (std::size_t r = 0; r < ids.size(); ++r)
    ids[r] = (*batch[static_cast<std::size_t>(lay.row_seq[r])])
        [static_cast<std::size_t>(lay.row_pos[r])];
  const k::AttnPlan full = k::BuildAttnPlan(lay.full, T);
  k::AttnPlan trim;
  if (opts.last_layer_trim)
    trim = k::BuildAttnPlan(lay.trim, T);
  Capacity(T, R, full, trim);
  auto up = [&](auto& dev, const auto& host) {
    if (!host.empty()) {
      QRR_HIP(hipMemcpyAsync(dev.p, host.data(), host.size() * sizeof(host[0]),
                             hipMemcpyHostToDevice, stream));
    }
  };
  up(d_tiles, full.tiles);
  up(d_qrs, full.q_row_slot);
  up(d_rso, full.row_slot_off);
  up(d_rs, full.row_slots);
  up(d_tiles2, trim.tiles);
  up(d_qrs2, trim.q_row_slot);
  QRR_HIP(hipMemsetAsync(d_zeros.p, 0, static_cast<std::size_t>(R + 1) * 4,
                         stream));
  QRR_HIP(hipMemsetAsync(d_ncnt.p, 0, static_cast<std::size_t>(T / 256 + 2) * 4,
                         stream));
  up(d_rso2, trim.row_slot_off);
  up(d_rs2, trim.row_slots);
  up(d_ids, ids);
  up(d_pos, lay.row_pos);
  up(d_keep, lay.keep_row);
  up(d_tilepos, lay.keep_pos);
  // Fragment buffers are zeroed once per batch: pad slots are never written and
  // V pad slots must be zero.
  const std::size_t kvn = static_cast<std::size_t>(full.nkt) * 8 * 8 * 256 * 2;
  QRR_HIP(hipMemsetAsync(kf.p, 0, kvn, stream));
  QRR_HIP(hipMemsetAsync(vf.p, 0, kvn, stream));
  QRR_HIP(hipMemsetAsync(
      qf.p, 0, static_cast<std::size_t>(full.ntiles) * 16 * 8 * 256 * 2,
      stream));

  Mark("start");
  k::EmbedGather(resid.p, embed.p, d_ids.p, T, stream);
  Mark("embed");
  bool in_norm_done = false;  // the previous layer's down GEMM already wrote
                              // this layer's input norm
  const float* delta =
      nullptr;  // pending residual add: only the trimmed last layer (per row)
  for (int l = 0; l < cfg.layers; ++l) {
    if (cancelled) {
      QRR_HIP(hipStreamSynchronize(stream));
      if (cancelled()) {
        FlushMarks();
        return Status::kCancelled;
      }
    }
    LayerW& w = layers[static_cast<std::size_t>(l)];
    const bool is_trim = opts.last_layer_trim && l == cfg.layers - 1;
    if (!in_norm_done)
      k::AddNorm(resid.p, nullptr, nullptr, w.in_norm.p, xn.p, kLdH, T, cfg.eps,
                 stream);
    in_norm_done = false;
    Mark("norm");
    if (!is_trim) {
      k::GemmQkvPrep(w.wqkv.p, xn.p, T, kLdH, kLdH, d_pos.p, w.q_norm.p,
                     w.k_norm.p, inv_freq.p, cfg.eps, d_rso.p, d_rs.p, kf.p,
                     vf.p, full.nkt, qf.p, d_qrs.p, stream);
      Mark("gemm_qkv");
      k::AttentionPacked(nullptr, qf.p, kf.p, vf.p, ctx.p, d_tiles.p,
                         full.ntiles, full.nkt, kLdQ, stream);
      Mark("attention");
      // resid += O projection, then the post-attention norm of the finished
      // rows into xn
      k::GemmResidNorm(w.wo.p, ctx.p, resid.p, T, 1024, 2048, kLdQ, kLdQ,
                       k::kLdR, d_ncnt.p, w.post_norm.p, xn.p, kLdH, cfg.eps,
                       stream);
      Mark("gemm_o");
      k::GemmGateUpSilu(w.wgu.p, xn.p, hbuf.p, T, 3072, 1024, kLdH, kLdH, kLdI,
                        stream);  // silu(gate) * up, bf16
      Mark("gemm_gate_up");
      if (l + 1 < cfg.layers) {  // resid += down projection, then the next
                                 // layer's input norm into xn
        k::GemmResidNorm(w.wdown.p, hbuf.p, resid.p, T, 1024, 3072, kLdI, kLdI,
                         k::kLdR, d_ncnt.p,
                         layers[static_cast<std::size_t>(l) + 1].in_norm.p,
                         xn.p, kLdH, cfg.eps, stream);
        in_norm_done = true;
      } else {
        k::GemmResid(w.wdown.p, hbuf.p, resid.p, T, 1024, 3072, kLdI, kLdI,
                     k::kLdR, stream);  // resid += down projection
      }
      Mark("gemm_down");
    } else {
      // Last layer: K and V for every token, everything else for the kept
      // rows only.
      k::Gemm(w.wqkv.p + static_cast<std::size_t>(2048) * kLdH, xn.p, wide.p, T,
              2048, 1024, kLdH, kLdH, 2048, stream);
      Mark("gemm_qkv");
      QRR_HIP(hipMemsetAsync(
          kf.p, 0, static_cast<std::size_t>(trim.nkt) * 8 * 8 * 256 * 2,
          stream));
      QRR_HIP(hipMemsetAsync(
          vf.p, 0, static_cast<std::size_t>(trim.nkt) * 8 * 8 * 256 * 2,
          stream));
      QRR_HIP(hipMemsetAsync(
          qf.p, 0, static_cast<std::size_t>(trim.ntiles) * 16 * 8 * 256 * 2,
          stream));
      k::KvPrepFrag(wide.p, 2048, d_pos.p, w.k_norm.p, inv_freq.p, d_rso2.p,
                    d_rs2.p, kf.p, vf.p, trim.nkt, T, cfg.eps, stream);
      Mark("qkv_prep");
      k::GatherRowsBf16(xn.p, d_keep.p, xq.p, kLdH, kLdH, R, stream);
      // Q of the R kept rows through the same fused epilogue as the other
      // layers (rows own no K/V slots here), so the Q bits are those of an
      // untrimmed layer.
      k::GemmQkvPrep(w.wqkv.p, xq.p, R, kLdH, kLdH, d_tilepos.p, w.q_norm.p,
                     w.k_norm.p, inv_freq.p, cfg.eps, d_zeros.p, d_rs2.p, kf.p,
                     vf.p, trim.nkt, qf.p, d_qrs2.p, stream);
      Mark("gemm_qkv");
      k::AttentionPacked(nullptr, qf.p, kf.p, vf.p, ctx.p, d_tiles2.p,
                         trim.ntiles, trim.nkt, kLdQ, stream);
      Mark("attention");
      k::Gemm(w.wo.p, ctx.p, obuf.p, R, 1024, 2048, kLdQ, kLdQ, 1024, stream);
      Mark("gemm_o");
      k::AddNorm(resid.p, d_keep.p, obuf.p, w.post_norm.p, xn.p, kLdH, R,
                 cfg.eps, stream);
      Mark("norm");
      k::GemmGateUpSilu(w.wgu.p, xn.p, hbuf.p, R, 3072, 1024, kLdH, kLdH, kLdI,
                        stream);
      Mark("gemm_gate_up");
      k::Gemm(w.wdown.p, hbuf.p, obuf.p, R, 1024, 3072, kLdI, kLdI, 1024,
              stream);
      Mark("gemm_down");
      delta = obuf.p;  // indexed by kept row
    }
    QRR_HIP(hipGetLastError());  // a failed kernel launch of this layer (the
                                 // kernels are launched asynchronously);
                                 // read and cleared, so the next request on
                                 // this thread does not inherit it
  }
  // Only the trimmed last layer leaves a pending per-row residual delta for
  // the final norm; every other layer has already added its projections to
  // resid. Then the readout: the head_ids rows of the output projection.
  k::FinalNorm(resid.p, d_keep.p, delta, final_norm.p, d_hidden.p, R, cfg.eps,
               stream);
  k::HeadRows(d_hidden.p, R, head_w, d_head_ids.p, NH, d_logits.p, stream);
  Mark("head");
  if (NH > 0) {
    QRR_HIP(hipMemcpyAsync(head_logits, d_logits.p,
                           static_cast<std::size_t>(R) * NH * 4,
                           hipMemcpyDeviceToHost, stream));
  }
  if (hidden != nullptr) {
    QRR_HIP(hipMemcpyAsync(hidden, d_hidden.p,
                           static_cast<std::size_t>(R) * 1024 * 4,
                           hipMemcpyDeviceToHost, stream));
  }
  QRR_HIP(hipStreamSynchronize(stream));
  QRR_HIP(hipGetLastError());  // after the micro-batch: any launch or execution
                               // error that surfaced during the run
  FlushMarks();
  (void)err;
  return Status::kOk;
}

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Create(const std::string& model_dir,
                                       const EngineOptions& opts,
                                       std::string* err) {
  try {
    auto impl = std::make_unique<Impl>();
    impl->opts = opts;
    if (!ReadConfig(model_dir, &impl->cfg, err))
      return nullptr;
    if (!IsQwen3_0_6B(impl->cfg)) {
      if (err)
        *err =
            "unsupported model shape for the hip backend (it runs the "
            "Qwen3-0.6B body only: 28 layers, hidden 1024, 16/8 heads of "
            "128, intermediate 3072)";
      return nullptr;
    }
    for (const std::int32_t id : opts.head_ids) {
      if (id < 0 || id >= impl->cfg.vocab) {
        if (err)
          *err = "head id " + std::to_string(id) + " is outside the vocabulary";
        return nullptr;
      }
    }
    if (!opts.head_ids.empty() && !opts.output_head) {
      if (err)
        *err = "head ids need the output projection";
      return nullptr;
    }
    QRR_HIP(hipStreamCreate(&impl->stream));
    impl->LoadWeights(model_dir);
    if (!opts.head_ids.empty()) {
      impl->d_head_ids.Alloc(opts.head_ids.size());
      QRR_HIP(hipMemcpy(impl->d_head_ids.p, opts.head_ids.data(),
                        opts.head_ids.size() * 4, hipMemcpyHostToDevice));
      impl->device_bytes += opts.head_ids.size() * 4;
    }
    QRR_HIP(hipStreamSynchronize(impl->stream));
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
  } catch (const std::exception& e) {
    if (err)
      *err = e.what();
    return nullptr;
  }
}

Status Engine::Score(const std::vector<std::vector<std::int32_t>>& seqs,
                     int keep_last, const std::function<bool()>& cancelled,
                     ScoreOutput* out, std::string* err,
                     std::size_t shared_prefix, bool want_hidden) {
  Impl& m = *impl_;
  try {
    if (keep_last < 1) {
      if (err)
        *err = "keep_last must be at least 1";
      return Status::kInvalid;
    }
    const std::size_t kl = static_cast<std::size_t>(keep_last);
    const std::size_t nh = m.opts.head_ids.size();
    out->head_logits.assign(seqs.size() * kl * nh, 0.0F);
    out->hidden.clear();
    if (want_hidden)
      out->hidden.assign(seqs.size() * kl * 1024, 0.0F);
    for (std::size_t i = 0; i < seqs.size(); ++i) {
      if (seqs[i].size() < kl) {
        if (err)
          *err = "sequence " + std::to_string(i) + " is shorter than the " +
                 std::to_string(kl) + " rows to read";
        return Status::kInvalid;
      }
      for (const std::int32_t id : seqs[i]) {
        if (id < 0 || id >= m.cfg.vocab) {
          if (err)
            *err = "token id out of range in sequence " + std::to_string(i);
          return Status::kInvalid;
        }
      }
    }
    std::vector<SeqShape> shapes;
    shapes.reserve(seqs.size());
    for (const auto& s : seqs)
      shapes.push_back({s.size(), m.BoundaryOf(s)});
    if (shared_prefix > 0 &&
        !SharedPrefixValid(seqs, shapes, shared_prefix, keep_last)) {
      if (err)
        *err =
            "the declared shared prefix is not every sequence's canonical "
            "boundary, or a sequence holds no own rows to read after it";
      return Status::kInvalid;
    }
    const auto batches = PlanMicroBatches(
        shapes, shared_prefix, keep_last, m.opts.last_layer_trim,
        static_cast<std::size_t>(m.opts.max_batch_tokens),
        static_cast<std::size_t>(m.opts.max_kv_slots));
    for (const auto& [i, j] : batches) {
      std::vector<const std::vector<std::int32_t>*> batch;
      for (std::size_t q = i; q < j; ++q)
        batch.push_back(&seqs[q]);
      const Status st = m.Forward(
          batch, keep_last, cancelled, out->head_logits.data() + i * kl * nh,
          want_hidden ? out->hidden.data() + i * kl * 1024 : nullptr, err,
          static_cast<int>(shared_prefix));
      if (st != Status::kOk)
        return st;
    }
    return Status::kOk;
  } catch (const DeviceError& e) {
    if (err)
      *err = e.what();
    return e.lost ? Status::kDeviceLost : Status::kFailed;
  } catch (const std::exception& e) {
    if (err)
      *err = e.what();
    return Status::kFailed;
  }
}

Status Engine::Logits(const float* hidden, int rows,
                      std::span<const std::int32_t> ids, float* out,
                      std::string* err) {
  Impl& m = *impl_;
  try {
    if (!m.opts.output_head) {
      if (err)
        *err = "this engine was created without the output projection";
      return Status::kInvalid;
    }
    if (rows <= 0)
      return Status::kOk;
    for (const std::int32_t id : ids) {
      if (id < 0 || id >= m.cfg.vocab) {
        if (err)
          *err = "vocabulary id " + std::to_string(id) + " out of range";
        return Status::kInvalid;
      }
    }
    const std::size_t r = static_cast<std::size_t>(rows);
    const std::size_t n =
        ids.empty() ? static_cast<std::size_t>(m.cfg.vocab) : ids.size();
    m.Grow(m.lg_in, r * 1024);
    m.Grow(m.lg_out, r * n);
    QRR_HIP(hipMemcpyAsync(m.lg_in.p, hidden, r * 1024 * 4,
                           hipMemcpyHostToDevice, m.stream));
    const std::int32_t* d_ids = nullptr;
    if (!ids.empty()) {
      m.Grow(m.lg_ids, n);
      QRR_HIP(hipMemcpyAsync(m.lg_ids.p, ids.data(), n * 4,
                             hipMemcpyHostToDevice, m.stream));
      d_ids = m.lg_ids.p;
    }
    k::HeadRows(m.lg_in.p, rows, m.head_w, d_ids, static_cast<int>(n),
                m.lg_out.p, m.stream);
    QRR_HIP(hipMemcpyAsync(out, m.lg_out.p, r * n * 4, hipMemcpyDeviceToHost,
                           m.stream));
    QRR_HIP(hipStreamSynchronize(m.stream));
    QRR_HIP(hipGetLastError());
    return Status::kOk;
  } catch (const DeviceError& e) {
    if (err)
      *err = e.what();
    return e.lost ? Status::kDeviceLost : Status::kFailed;
  } catch (const std::exception& e) {
    if (err)
      *err = e.what();
    return Status::kFailed;
  }
}

std::size_t Engine::Boundary(const std::vector<std::int32_t>& ids) const {
  return impl_->BoundaryOf(ids);
}

const Config& Engine::config() const {
  return impl_->cfg;
}
bool Engine::HasOutputHead() const {
  return impl_->opts.output_head;
}
const std::string& Engine::OutputHeadName() const {
  return impl_->head.describe;
}
const std::map<std::string, double>& Engine::Profile() const {
  return impl_->profile;
}
void Engine::ResetProfile() {
  impl_->profile.clear();
}
std::size_t Engine::WeightBytes() const {
  return impl_->weight_bytes;
}
std::size_t Engine::DeviceBytes() const {
  return impl_->device_bytes;
}

}  // namespace gufo::models::qwen3_guard::backbone::hip
