// Host-only planning for the sized GPU backend; see plan.hpp and shape.hpp.
// Written for this extension.
#include "src/backbone/hipx/plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gufo::models::qwen3_guard::backbone::hipx {

bool MeetsKernelRequirements(const Config& c, std::string* why) {
  auto fail = [&](const std::string& m) {
    if (why != nullptr)
      *why = m;
    return false;
  };
  if (c.layers <= 0 || c.hidden <= 0 || c.heads <= 0 || c.kv_heads <= 0 ||
      c.inter <= 0 || c.vocab <= 0)
    return fail("a model dimension is missing or not positive");
  if (c.head_dim != kHeadDim)
    return fail("head_dim is " + std::to_string(c.head_dim) +
                "; the attention kernels need 128");
  if (c.heads % c.kv_heads != 0)
    return fail("num_attention_heads is not a multiple of num_key_value_heads");
  const int group = c.heads / c.kv_heads;
  if (group != 1 && group != 2 && group != 4 && group != 8)
    return fail(std::to_string(group) +
                " query heads per key/value head; the attention kernel has "
                "instances for 1, 2, 4 and 8");
  const long long qw = static_cast<long long>(c.heads) * c.head_dim;
  const long long kw = static_cast<long long>(c.kv_heads) * c.head_dim;
  const long long outs[] = {qw + 2 * kw, c.hidden, 2LL * c.inter};
  for (const long long n : outs)
    if (n % 128 != 0)
      return fail("a projection has " + std::to_string(n) +
                  " output rows; the GEMM needs a multiple of 128");
  const long long ks[] = {c.hidden, qw, c.inter};
  for (const long long k : ks)
    if (k % 64 != 0)
      return fail("a projection reduces over " + std::to_string(k) +
                  " inputs; the GEMM needs a multiple of 64");
  if (!(c.eps > 0.0F) || !(c.rope_theta > 0.0))
    return fail("rms_norm_eps and rope_theta must be positive");
  return true;
}

bool MakeShape(const Config& cfg, Shape* out, std::string* why) {
  const std::string size = SizeName(cfg);
  if (size.empty()) {
    if (why != nullptr)
      *why =
          "unsupported model shape for the sized hip backend (" +
          std::to_string(cfg.layers) + " layers, hidden " +
          std::to_string(cfg.hidden) + ", heads " + std::to_string(cfg.heads) +
          "/" + std::to_string(cfg.kv_heads) + " x " +
          std::to_string(cfg.head_dim) + ", intermediate " +
          std::to_string(cfg.inter) +
          "); it runs the Qwen3 dense shapes of the size table: 28 x 1024 "
          "(0.6B), 36 x 2560 (4B), 36 x 4096 (8B)";
    return false;
  }
  std::string req;
  if (!MeetsKernelRequirements(cfg, &req)) {
    if (why != nullptr)
      *why = "the sized hip backend cannot run this shape: " + req;
    return false;
  }
  Shape s;
  s.layers = cfg.layers;
  s.hidden = cfg.hidden;
  s.heads = cfg.heads;
  s.kv_heads = cfg.kv_heads;
  s.head_dim = cfg.head_dim;
  s.inter = cfg.inter;
  s.vocab = cfg.vocab;
  s.eps = cfg.eps;
  s.rope_theta = cfg.rope_theta;
  s.tied = cfg.tied;
  s.size = size;
  *out = s;
  return true;
}

bool ChooseHead(const Shape& s, bool output_head, bool has_stored_lm_head,
                bool prefer_stored, HeadChoice* out, std::string* err) {
  if (!output_head) {
    out->kind = HeadKind::kNone;
    out->describe = "none";
    return true;
  }
  if (!s.tied) {
    if (!has_stored_lm_head) {
      if (err != nullptr)
        *err = "missing tensor lm_head.weight (tie_word_embeddings is false)";
      return false;
    }
    out->kind = HeadKind::kStored;
    out->describe = "lm_head.weight";
  } else if (has_stored_lm_head && prefer_stored) {
    out->kind = HeadKind::kStored;
    out->describe = "lm_head.weight (preferred over the tied embedding)";
  } else {
    out->kind = HeadKind::kEmbedding;
    out->describe = has_stored_lm_head
                        ? "tied embedding (the stored lm_head.weight is not "
                          "uploaded)"
                        : "tied embedding";
  }
  return true;
}

const char* BufName(Buf b) {
  switch (b) {
    case Buf::kEmbed:
      return "embed";
    case Buf::kFinalNorm:
      return "final_norm";
    case Buf::kHead:
      return "lm_head";
    case Buf::kInNorm:
      return "input_norm";
    case Buf::kPostNorm:
      return "post_attention_norm";
    case Buf::kQNorm:
      return "q_norm";
    case Buf::kKNorm:
      return "k_norm";
    case Buf::kQkv:
      return "qkv";
    case Buf::kO:
      return "o";
    case Buf::kGateUp:
      return "gate_up";
    case Buf::kDown:
      return "down";
  }
  return "unknown";
}

WeightPlan PlanWeights(const Shape& s, const HeadChoice& head) {
  using U = std::uint64_t;
  const U H = static_cast<U>(s.hidden), I = static_cast<U>(s.inter),
          V = static_cast<U>(s.vocab), D = static_cast<U>(s.head_dim),
          QW = static_cast<U>(s.QWidth()), KW = static_cast<U>(s.KvWidth()),
          QKV = static_cast<U>(s.QkvWidth()), LH = static_cast<U>(s.LdH()),
          LQ = static_cast<U>(s.LdQ()), LI = static_cast<U>(s.LdI());
  WeightPlan plan;
  auto buffer = [&](Buf b, int layer, U rows, U ld, bool pitched) {
    plan.buffers.push_back({b, layer, rows, ld, pitched});
    plan.bf16_bytes += rows * ld * 2;
  };
  // A vector (1-D tensor) or a matrix copied packed.
  auto packed = [&](const std::string& name, std::vector<U> shape, Buf b,
                    int layer) {
    const U rows = shape.size() == 2 ? shape[0] : 1;
    const U cols = shape.back();
    plan.copies.push_back({name, std::move(shape), b, layer, 0, rows, cols, cols});
  };
  // A matrix copied at row row0 of a pitched buffer.
  auto pitched = [&](const std::string& name, U rows, U cols, Buf b, int layer,
                     U row0, U ld) {
    plan.copies.push_back({name, {rows, cols}, b, layer, row0, rows, cols, ld});
  };
  buffer(Buf::kEmbed, -1, V, H, false);
  packed("model.embed_tokens.weight", {V, H}, Buf::kEmbed, -1);
  buffer(Buf::kFinalNorm, -1, 1, H, false);
  packed("model.norm.weight", {H}, Buf::kFinalNorm, -1);
  if (head.kind == HeadKind::kStored) {
    buffer(Buf::kHead, -1, V, H, false);
    packed("lm_head.weight", {V, H}, Buf::kHead, -1);
  }
  for (int l = 0; l < s.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    buffer(Buf::kInNorm, l, 1, H, false);
    packed(p + "input_layernorm.weight", {H}, Buf::kInNorm, l);
    buffer(Buf::kPostNorm, l, 1, H, false);
    packed(p + "post_attention_layernorm.weight", {H}, Buf::kPostNorm, l);
    buffer(Buf::kQNorm, l, 1, D, false);
    packed(p + "self_attn.q_norm.weight", {D}, Buf::kQNorm, l);
    buffer(Buf::kKNorm, l, 1, D, false);
    packed(p + "self_attn.k_norm.weight", {D}, Buf::kKNorm, l);
    buffer(Buf::kQkv, l, QKV, LH, true);
    pitched(p + "self_attn.q_proj.weight", QW, H, Buf::kQkv, l, 0, LH);
    pitched(p + "self_attn.k_proj.weight", KW, H, Buf::kQkv, l, QW, LH);
    pitched(p + "self_attn.v_proj.weight", KW, H, Buf::kQkv, l, QW + KW, LH);
    buffer(Buf::kO, l, H, LQ, true);
    pitched(p + "self_attn.o_proj.weight", H, QW, Buf::kO, l, 0, LQ);
    buffer(Buf::kGateUp, l, 2 * I, LH, true);
    pitched(p + "mlp.gate_proj.weight", I, H, Buf::kGateUp, l, 0, LH);
    pitched(p + "mlp.up_proj.weight", I, H, Buf::kGateUp, l, I, LH);
    buffer(Buf::kDown, l, H, LI, true);
    pitched(p + "mlp.down_proj.weight", H, I, Buf::kDown, l, 0, LI);
  }
  plan.inv_freq_bytes = static_cast<U>(s.head_dim / 2) * 4;
  return plan;
}

std::vector<float> InvFreq(const Shape& s) {
  const int half = s.head_dim / 2;
  std::vector<float> inv(static_cast<std::size_t>(half));
  for (int i = 0; i < half; ++i) {
    const float e = static_cast<float>(2 * i) / static_cast<float>(s.head_dim);
    inv[static_cast<std::size_t>(i)] =
        1.0F / std::pow(static_cast<float>(s.rope_theta), e);
  }
  return inv;
}

RowLayout PlanRows(std::span<const SeqRows> seqs) {
  RowLayout lay;
  std::size_t total = 0;
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    const SeqRows& s = seqs[i];
    if (s.len == 0)
      throw std::invalid_argument("sequence " + std::to_string(i) +
                                  " is empty");
    for (std::size_t k = 0; k < s.keep.size(); ++k)
      if (s.keep[k] < 0 || static_cast<std::size_t>(s.keep[k]) >= s.len ||
          (k > 0 && s.keep[k] <= s.keep[k - 1]))
        throw std::invalid_argument(
            "sequence " + std::to_string(i) +
            ": kept rows must be ascending positions of the sequence");
    total += s.len;
  }
  if (total > static_cast<std::size_t>(
                  std::numeric_limits<std::int32_t>::max()))
    throw std::invalid_argument("too many rows for one forward");
  lay.rows = static_cast<int>(total);
  lay.seq_start.reserve(total);
  lay.pos.reserve(total);
  std::int32_t off = 0;
  for (const SeqRows& s : seqs) {
    const auto n = static_cast<std::int32_t>(s.len);
    for (std::int32_t p = 0; p < n; ++p) {
      lay.seq_start.push_back(off);
      lay.pos.push_back(p);
    }
    for (const int k : s.keep)
      lay.keep_row.push_back(off + k);
    off += n;
  }
  return lay;
}

std::vector<std::pair<std::size_t, std::size_t>> PlanForwards(
    std::span<const SeqRows> seqs, std::size_t max_rows) {
  std::vector<std::pair<std::size_t, std::size_t>> out;
  std::size_t i = 0;
  while (i < seqs.size()) {
    std::size_t j = i;
    std::size_t rows = 0;
    while (j < seqs.size()) {
      if (j > i && rows + seqs[j].len > max_rows)
        break;
      rows += seqs[j].len;
      ++j;
    }
    out.emplace_back(i, j);
    i = j;
  }
  return out;
}

std::size_t Workspace::Bytes() const {
  return 4 * (ids + seq_start + pos + keep + head_ids) +
         4 * (resid + big + hidden + logits) + 2 * (xn + ctx + act);
}

Workspace CountWorkspace(const Shape& s, int rows, int kept, int head_ids) {
  const std::size_t t = static_cast<std::size_t>(std::max(rows, 0));
  const std::size_t r = static_cast<std::size_t>(std::max(kept, 0));
  const std::size_t n = static_cast<std::size_t>(std::max(head_ids, 0));
  const std::size_t H = static_cast<std::size_t>(s.hidden);
  const std::size_t widest = std::max<std::size_t>(
      {static_cast<std::size_t>(s.QkvWidth()),
       2 * static_cast<std::size_t>(s.inter), H});
  Workspace w;
  w.ids = t;
  w.seq_start = t;
  w.pos = t;
  w.keep = r;
  w.head_ids = n;
  w.resid = t * H;
  w.big = t * widest;
  w.hidden = r * H;
  w.logits = r * n;
  w.xn = t * static_cast<std::size_t>(s.LdH());
  w.ctx = t * static_cast<std::size_t>(s.LdQ());
  w.act = t * static_cast<std::size_t>(s.LdI());
  return w;
}

}  // namespace gufo::models::qwen3_guard::backbone::hipx
