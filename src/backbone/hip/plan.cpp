// Host-only planning for the HIP backend; see plan.hpp. BuildAttnPlan is
// moved unchanged from gufo src/models/qwen3_reranker/hip/kernels.hip at
// 06aea4c2 (MIT, gufo contributors); the rest repeats the donor engine's
// loops (engine.cpp: LoadWeights, Capacity, Forward, Score) as functions.
#include "src/backbone/hip/plan.hpp"

#include <algorithm>
#include <stdexcept>

#include "src/backbone/hip/rr_plan.hpp"

namespace gufo::models::qwen3_guard::backbone::hip {

namespace k {

AttnPlan BuildAttnPlan(const std::vector<SeqSpec>& seqs, int rows) {
  std::vector<rra::SeqSpec> sp;
  sp.reserve(seqs.size());
  for (const SeqSpec& s : seqs)
    sp.push_back(
        {s.q_row0, s.q_count, s.first_pos, s.pre_len, s.own_row, s.pre_row0});
  rra::Plan pl = rra::BuildPlan(sp);
  rra::RowSlots rs = rra::BuildRowSlots(pl.slot_row, rows);
  AttnPlan out;
  out.tiles.reserve(pl.tiles.size() * 4);
  for (const rra::Tile& t : pl.tiles) {
    out.tiles.push_back(t.q_begin);
    out.tiles.push_back(t.q_count);
    out.tiles.push_back(t.slot_base);
    out.tiles.push_back(t.pos0);
  }
  out.ntiles = static_cast<std::uint32_t>(pl.tiles.size());
  out.nkt = pl.nkt;
  out.q_row_slot = std::move(pl.q_row_slot);
  out.row_slot_off = std::move(rs.off);
  out.row_slots = std::move(rs.slots);
  return out;
}

}  // namespace k

namespace {

std::size_t Aligned(std::size_t n) {
  return (n + 31) / 32 * 32;
}

}  // namespace

bool ChooseOutputHead(const Config& cfg, bool has_stored_lm_head,
                      bool prefer_stored, OutputHead* out, std::string* err) {
  if (!cfg.tied) {
    if (!has_stored_lm_head) {
      if (err != nullptr)
        *err = "missing tensor lm_head.weight (tie_word_embeddings is false)";
      return false;
    }
    out->stored = true;
    out->describe = "lm_head.weight";
  } else if (has_stored_lm_head && prefer_stored) {
    out->stored = true;
    out->describe = "lm_head.weight (preferred over the tied embedding)";
  } else {
    out->stored = false;
    out->describe = has_stored_lm_head
                        ? "tied embedding (the stored lm_head.weight is not "
                          "read on this backend)"
                        : "tied embedding";
  }
  return true;
}

WeightPlan PlanWeights(const Config& cfg, const OutputHead& head) {
  using U = std::uint64_t;
  const U H = static_cast<U>(cfg.hidden), I = static_cast<U>(cfg.inter),
          V = static_cast<U>(cfg.vocab), D = static_cast<U>(cfg.head_dim),
          QW = static_cast<U>(cfg.heads) * D,
          KW = static_cast<U>(cfg.kv_heads) * D;
  WeightPlan plan;
  auto buffer = [&](WeightBuffer b, int layer, U elements, bool pitched) {
    plan.buffers.push_back({b, layer, elements, pitched});
    plan.bytes += elements * 2;
  };
  auto packed = [&](const std::string& name, std::vector<U> shape,
                    WeightBuffer b, int layer) {
    const U rows = shape.size() == 2 ? shape[0] : 1;
    const U cols = shape.back();
    plan.copies.push_back({name, std::move(shape), b, layer, rows, cols, 0, cols});
  };
  auto pitched = [&](const std::string& name, U rows, U cols, WeightBuffer b,
                     int layer, U row0, U ld) {
    plan.copies.push_back({name, {rows, cols}, b, layer, rows, cols, row0, ld});
  };
  buffer(WeightBuffer::kEmbed, -1, V * H, false);
  packed("model.embed_tokens.weight", {V, H}, WeightBuffer::kEmbed, -1);
  buffer(WeightBuffer::kFinalNorm, -1, H, false);
  packed("model.norm.weight", {H}, WeightBuffer::kFinalNorm, -1);
  if (head.stored) {
    buffer(WeightBuffer::kHead, -1, V * H, false);
    packed("lm_head.weight", {V, H}, WeightBuffer::kHead, -1);
  }
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    buffer(WeightBuffer::kInNorm, l, H, false);
    packed(p + "input_layernorm.weight", {H}, WeightBuffer::kInNorm, l);
    buffer(WeightBuffer::kPostNorm, l, H, false);
    packed(p + "post_attention_layernorm.weight", {H}, WeightBuffer::kPostNorm,
           l);
    buffer(WeightBuffer::kQNorm, l, D, false);
    packed(p + "self_attn.q_norm.weight", {D}, WeightBuffer::kQNorm, l);
    buffer(WeightBuffer::kKNorm, l, D, false);
    packed(p + "self_attn.k_norm.weight", {D}, WeightBuffer::kKNorm, l);
    // Linear weights are repacked with row pitch k + 64 (same bytes per row,
    // padding never read).
    buffer(WeightBuffer::kO, l, H * kLdQ, true);
    pitched(p + "self_attn.o_proj.weight", H, QW, WeightBuffer::kO, l, 0, kLdQ);
    buffer(WeightBuffer::kDown, l, H * kLdI, true);
    pitched(p + "mlp.down_proj.weight", H, I, WeightBuffer::kDown, l, 0, kLdI);
    // Fused projections: exact byte copies of the three (two) matrices,
    // stacked row-wise (row pitch k + 64).
    buffer(WeightBuffer::kQkv, l, (QW + 2 * KW) * kLdH, true);
    pitched(p + "self_attn.q_proj.weight", QW, H, WeightBuffer::kQkv, l, 0,
            kLdH);
    pitched(p + "self_attn.k_proj.weight", KW, H, WeightBuffer::kQkv, l, QW,
            kLdH);
    pitched(p + "self_attn.v_proj.weight", KW, H, WeightBuffer::kQkv, l,
            QW + KW, kLdH);
    buffer(WeightBuffer::kGateUp, l, 2 * I * kLdH, true);
    pitched(p + "mlp.gate_proj.weight", I, H, WeightBuffer::kGateUp, l, 0,
            kLdH);
    pitched(p + "mlp.up_proj.weight", I, H, WeightBuffer::kGateUp, l, I, kLdH);
  }
  return plan;
}

std::size_t BoundaryOf(std::span<const std::int32_t> ids,
                       const std::vector<std::vector<std::int32_t>>& prefixes) {
  std::size_t best = 0;
  for (const auto& p : prefixes) {
    if (p.empty() || p.size() > ids.size() || p.size() <= best)
      continue;
    if (std::equal(p.begin(), p.end(), ids.begin()))
      best = p.size();
  }
  return best;
}

std::size_t SeqSlots(const SeqShape& s, std::size_t shared, int keep_last,
                     bool trim) {
  std::size_t full;
  if (shared > 0)
    full = Aligned(s.len);
  else
    full = s.boundary > 0 && s.boundary < s.len
               ? Aligned(s.boundary) + Aligned(s.len)
               : Aligned(s.len);
  if (!trim)
    return full;
  std::size_t kept = 0;
  const std::size_t k = static_cast<std::size_t>(std::max(keep_last, 1));
  for (std::size_t p = s.len >= k ? s.len - k : 0; p < s.len; ++p)
    kept += Aligned(p + 1);
  return std::max(full, kept);
}

std::vector<std::pair<std::size_t, std::size_t>> PlanMicroBatches(
    std::span<const SeqShape> seqs, std::size_t shared, int keep_last,
    bool trim, std::size_t max_tokens, std::size_t max_slots) {
  std::vector<std::pair<std::size_t, std::size_t>> out;
  std::size_t i = 0;
  while (i < seqs.size()) {
    std::size_t j = i;
    std::size_t tokens = shared;
    std::size_t slots = Aligned(shared);
    while (j < seqs.size()) {
      const std::size_t own = seqs[j].len - shared;
      const std::size_t sl = SeqSlots(seqs[j], shared, keep_last, trim);
      if (j > i && (tokens + own > max_tokens || slots + sl > max_slots))
        break;
      tokens += own;
      slots += sl;
      ++j;
    }
    out.emplace_back(i, j);
    i = j;
  }
  return out;
}

ForwardLayout PlanForward(std::span<const SeqShape> seqs, int shared,
                          int keep_last, bool trim) {
  if (keep_last < 1)
    throw std::invalid_argument("keep_last must be at least 1");
  if (shared < 0)
    throw std::invalid_argument("negative shared prefix");
  const std::size_t sh = static_cast<std::size_t>(shared);
  const std::size_t kl = static_cast<std::size_t>(keep_last);
  for (std::size_t s = 0; s < seqs.size(); ++s) {
    if (seqs[s].len < kl)
      throw std::invalid_argument("sequence " + std::to_string(s) +
                                  " is shorter than the kept rows");
    if (sh > 0 && (seqs[s].len < sh + kl || seqs[s].boundary != sh))
      throw std::invalid_argument(
          "sequence " + std::to_string(s) +
          " does not hold the shared prefix as its boundary plus its own "
          "kept rows");
  }
  ForwardLayout lay;
  int T = shared;
  for (const SeqShape& s : seqs)
    T += static_cast<int>(s.len) - shared;
  lay.rows = T;
  lay.row_seq.assign(static_cast<std::size_t>(T), 0);
  lay.row_pos.assign(static_cast<std::size_t>(T), 0);
  for (int i = 0; i < shared; ++i)
    lay.row_pos[static_cast<std::size_t>(i)] = i;
  int off = shared;
  std::vector<int> bnd(seqs.size(), 0);
  for (std::size_t s = 0; s < seqs.size(); ++s) {
    const int n = static_cast<int>(seqs[s].len) - shared;
    for (int i = 0; i < n; ++i) {
      const std::size_t row = static_cast<std::size_t>(off + i);
      lay.row_seq[row] = static_cast<std::int32_t>(s);
      lay.row_pos[row] = shared + i;
    }
    lay.seq_off.push_back(off);
    if (shared == 0 && seqs[s].boundary > 0 && seqs[s].boundary < seqs[s].len)
      bnd[s] = static_cast<int>(seqs[s].boundary);
    off += n;
  }
  // Kept rows: the last keep_last positions of every sequence (own rows).
  for (std::size_t s = 0; s < seqs.size(); ++s) {
    const int len = static_cast<int>(seqs[s].len);
    for (int p = len - keep_last; p < len; ++p) {
      lay.keep_row.push_back(lay.seq_off[s] + (p - shared));
      lay.keep_pos.push_back(p);
    }
  }
  // Full plan: a shared prefix is its own sequence; a sequence with a
  // canonical boundary B is two, [0, B) and [B, n).
  if (shared > 0)
    lay.full.push_back({0, shared, 0, 0, 0, 0});
  for (std::size_t s = 0; s < seqs.size(); ++s) {
    const int o = lay.seq_off[s];
    const int n = static_cast<int>(seqs[s].len) - shared;
    const int b = bnd[s];
    if (b > 0) {
      lay.full.push_back({o, b, 0, 0, o, 0});
      lay.full.push_back({o + b, n - b, b, b, o + b, o});
    } else {
      lay.full.push_back({o, n, shared, shared, o, 0});
    }
  }
  // Trimmed last layer: one query per kept row, over its own sequence's keys
  // 0..p (the donor's trimmed spec, at each kept position).
  if (trim) {
    for (std::size_t r = 0; r < lay.keep_row.size(); ++r) {
      const std::size_t s = r / kl;
      const int o = lay.seq_off[s];
      const int p = lay.keep_pos[r];
      const int b = bnd[s];
      const int q = static_cast<int>(r);
      if (b > 0 && p >= b)
        lay.trim.push_back({q, 1, p, b, o + b, o});
      else if (b > 0)
        lay.trim.push_back({q, 1, p, 0, o, 0});
      else
        lay.trim.push_back({q, 1, p, shared, o, 0});
    }
  }
  return lay;
}

bool SharedPrefixValid(std::span<const std::vector<std::int32_t>> seqs,
                       std::span<const SeqShape> shapes, std::size_t shared,
                       int keep_last) {
  if (shared == 0 || seqs.empty() || seqs.size() != shapes.size() ||
      keep_last < 1)
    return false;
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    if (shapes[i].boundary != shared || shapes[i].len != seqs[i].size() ||
        seqs[i].size() < shared + static_cast<std::size_t>(keep_last) ||
        !std::equal(seqs[0].begin(),
                    seqs[0].begin() + static_cast<std::ptrdiff_t>(shared),
                    seqs[i].begin()))
      return false;
  }
  return true;
}

std::size_t ActivationCounts::Bytes() const {
  const std::size_t i32 = ncnt + ids + pos + keep + tilepos + zeros + tiles +
                          tiles2 + qrs + qrs2 + rso + rs + rso2 + rs2;
  const std::size_t f32 = resid + wide + obuf + hidden + logits;
  const std::size_t h16 = kf + vf + qf + xn + xq + ctx + hbuf;
  return 4 * (i32 + f32) + 2 * h16;
}

ActivationCounts CountActivations(int rows, int kept, const k::AttnPlan& full,
                                  const k::AttnPlan& trim, int head_ids) {
  const std::size_t t = static_cast<std::size_t>(rows),
                    p = static_cast<std::size_t>(kept);
  const std::size_t nkt = std::max(full.nkt, trim.nkt),
                    ntiles = std::max(full.ntiles, trim.ntiles);
  ActivationCounts c{};
  c.ncnt = t / 256 + 2;
  c.ids = t;
  c.pos = t;
  c.keep = p;
  c.tilepos = p;
  c.zeros = p + 1;
  c.tiles = full.tiles.size();
  c.tiles2 = trim.tiles.size();
  c.qrs = full.q_row_slot.size();
  c.qrs2 = trim.q_row_slot.size();
  c.rso = full.row_slot_off.size();
  c.rs = full.row_slots.size();
  c.rso2 = trim.row_slot_off.size();
  c.rs2 = trim.row_slots.size();
  c.resid = t * k::kLdR;
  c.wide = t * 2048;
  c.obuf = t * 1024;
  c.hidden = p * 1024;
  c.logits = p * static_cast<std::size_t>(std::max(head_ids, 0));
  c.kf = nkt * 8 * 8 * 256;
  c.vf = nkt * 8 * 8 * 256;
  c.qf = ntiles * 16 * 8 * 256;
  c.xn = t * kLdH;
  c.xq = p * kLdH;
  c.ctx = t * kLdQ;
  c.hbuf = t * kLdI;
  return c;
}

}  // namespace gufo::models::qwen3_guard::backbone::hip
