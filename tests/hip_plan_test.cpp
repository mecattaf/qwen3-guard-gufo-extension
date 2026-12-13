// CPU test of the hip backend's host planner (src/backbone/hip/plan.hpp): no
// GPU, no HIP header, no model needed.
//   - row pitches and shape constants are the donor's;
//   - the output-head choice mirrors the CPU backend;
//   - the weight plan: every tensor, shape, stacking offset and pitch of the
//     donor's LoadWeights, copies in bounds and disjoint, the byte count;
//     with GUFO_QWEN3_GUARD_GEN_MODEL (or --model DIR) also every planned
//     tensor against the checkpoint's own header (names, shapes, BF16, and
//     the separate lm_head.weight);
//   - the canonical boundary, the K/V slot rule and the micro-batch planner;
//   - the packed forward layout: every query of every attention plan (full,
//     shared prefix, boundary split, trimmed last layer with several kept
//     rows) reads exactly the packed rows of its own sequence's positions
//     0..p, checked key by key;
//   - the activation and device byte estimate.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/hip/plan.hpp"
#include "src/backbone/hip/rr_plan.hpp"
#include "src/backbone/tensor_file.hpp"

namespace bb = gufo::models::qwen3_guard::backbone;
namespace hp = gufo::models::qwen3_guard::backbone::hip;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

bb::Config Qwen3_0_6B(bool tied) {
  bb::Config c;
  c.layers = 28;
  c.hidden = 1024;
  c.heads = 16;
  c.kv_heads = 8;
  c.head_dim = 128;
  c.inter = 3072;
  c.vocab = 151936;
  c.max_positions = 40960;
  c.tied = tied;
  c.architectures = {"Qwen3ForCausalLM"};
  return c;
}

std::size_t Aligned(std::size_t n) {
  return (n + 31) / 32 * 32;
}

void TestConstants() {
  Expect(hp::kLdH == 1088 && hp::kLdQ == 2112 && hp::kLdI == 3136 &&
             hp::k::kLdR == 1056,
         "row pitches are the donor's (k + 64; residual 1024 + 32)");
  Expect(hp::k::kHidden == 1024 && hp::k::kHeads == 16 &&
             hp::k::kKvHeads == 8 && hp::k::kHeadDim == 128 &&
             hp::k::kInter == 3072 && hp::k::kQWidth == 2048 &&
             hp::k::kKvWidth == 1024,
         "kernel shape constants are Qwen3-0.6B's");
  Expect(bb::IsQwen3_0_6B(Qwen3_0_6B(true)),
         "the planner's test config is the shape the engine accepts");
}

void TestOutputHead() {
  hp::OutputHead h;
  std::string err;
  const bb::Config tied = Qwen3_0_6B(true), untied = Qwen3_0_6B(false);
  Expect(hp::ChooseOutputHead(tied, false, false, &h, &err) && !h.stored,
         "tied, no lm_head.weight: the embedding");
  Expect(hp::ChooseOutputHead(tied, true, false, &h, &err) && !h.stored,
         "tied with a stored lm_head.weight: the embedding, as transformers "
         "ties it (the CPU backend's default)");
  Expect(hp::ChooseOutputHead(tied, true, true, &h, &err) && h.stored,
         "tied, stored head preferred: lm_head.weight");
  Expect(hp::ChooseOutputHead(untied, true, false, &h, &err) && h.stored,
         "untied: lm_head.weight");
  err.clear();
  Expect(!hp::ChooseOutputHead(untied, false, false, &h, &err) && !err.empty(),
         "untied without lm_head.weight: refused");
}

void TestWeightPlan() {
  const bb::Config cfg = Qwen3_0_6B(true);
  for (const bool stored : {false, true}) {
    hp::OutputHead head;
    head.stored = stored;
    const hp::WeightPlan plan = hp::PlanWeights(cfg, head);
    const std::string tag = stored ? " (lm_head.weight)" : " (tied)";
    Expect(plan.copies.size() ==
               static_cast<std::size_t>(2 + (stored ? 1 : 0) + 28 * 11),
           "one copy per tensor: embed, norm, [head], 11 per layer" + tag);
    std::map<std::pair<hp::WeightBuffer, int>, hp::WeightBufferSize> buf;
    std::uint64_t bytes = 0;
    for (const auto& b : plan.buffers) {
      buf[{b.buffer, b.layer}] = b;
      bytes += b.elements * 2;
    }
    Expect(buf.size() == plan.buffers.size(), "buffers are distinct" + tag);
    Expect(bytes == plan.bytes, "byte count is the buffers' sum" + tag);
    // Expected bytes: the donor's sizes.
    const std::uint64_t H = 1024, I = 3072, V = 151936, D = 128;
    const std::uint64_t per_layer =
        2 * H + 2 * D + H * 2112 + H * 3136 + 4096 * 1088 + 2 * I * 1088;
    const std::uint64_t expect =
        2 * ((stored ? 2 : 1) * V * H + H + 28 * per_layer);
    Expect(plan.bytes == expect,
           "device weight bytes " + std::to_string(plan.bytes) + tag);
    // Bounds and disjointness per buffer.
    bool in_bounds = true, disjoint = true, shapes = true;
    std::map<std::pair<hp::WeightBuffer, int>,
             std::vector<std::pair<std::uint64_t, std::uint64_t>>>
        rows;
    for (const auto& c : plan.copies) {
      const auto it = buf.find({c.buffer, c.layer});
      if (it == buf.end()) {
        in_bounds = false;
        continue;
      }
      if (c.cols > c.ld || (c.row0 + c.rows) * c.ld > it->second.elements)
        in_bounds = false;
      std::uint64_t n = 1;
      for (const auto d : c.shape)
        n *= d;
      if (n != c.rows * c.cols)
        shapes = false;
      for (const auto& [a, b] : rows[{c.buffer, c.layer}])
        if (c.row0 < b && a < c.row0 + c.rows)
          disjoint = false;
      rows[{c.buffer, c.layer}].push_back({c.row0, c.row0 + c.rows});
    }
    Expect(in_bounds, "every copy fits its buffer, cols <= pitch" + tag);
    Expect(disjoint, "copies into one buffer do not overlap" + tag);
    Expect(shapes, "rows x cols equals the stored shape" + tag);
    // Stacking and pitches of layer 0 (the donor's LoadWeights).
    std::map<std::string, hp::WeightCopy> by;
    for (const auto& c : plan.copies)
      by[c.tensor] = c;
    const std::string p = "model.layers.0.";
    auto at = [&](const std::string& n, hp::WeightBuffer b, std::uint64_t r0,
                  std::uint64_t ld, std::vector<std::uint64_t> shape) {
      const auto it = by.find(n);
      return it != by.end() && it->second.buffer == b &&
             it->second.row0 == r0 && it->second.ld == ld &&
             it->second.shape == shape;
    };
    Expect(at(p + "self_attn.q_proj.weight", hp::WeightBuffer::kQkv, 0, 1088,
              {2048, 1024}) &&
               at(p + "self_attn.k_proj.weight", hp::WeightBuffer::kQkv, 2048,
                  1088, {1024, 1024}) &&
               at(p + "self_attn.v_proj.weight", hp::WeightBuffer::kQkv, 3072,
                  1088, {1024, 1024}),
           "q, k, v stacked at rows 0, 2048, 3072, pitch 1088" + tag);
    Expect(at(p + "mlp.gate_proj.weight", hp::WeightBuffer::kGateUp, 0, 1088,
              {3072, 1024}) &&
               at(p + "mlp.up_proj.weight", hp::WeightBuffer::kGateUp, 3072,
                  1088, {3072, 1024}),
           "gate then up at rows 0 and 3072, pitch 1088" + tag);
    Expect(at(p + "self_attn.o_proj.weight", hp::WeightBuffer::kO, 0, 2112,
              {1024, 2048}) &&
               at(p + "mlp.down_proj.weight", hp::WeightBuffer::kDown, 0, 3136,
                  {1024, 3072}),
           "o pitch 2112, down pitch 3136" + tag);
    Expect(at("model.embed_tokens.weight", hp::WeightBuffer::kEmbed, 0, 1024,
              {151936, 1024}) &&
               at("model.norm.weight", hp::WeightBuffer::kFinalNorm, 0, 1024,
                  {1024}) &&
               (by.count("lm_head.weight") == (stored ? 1U : 0U)),
           "embedding packed, final norm, lm_head only when used" + tag);
  }
}

// The planned tensors against a real checkpoint header.
void TestCheckpoint(const std::string& dir) {
  bb::Config cfg;
  std::string err;
  if (!bb::ReadConfig(dir, &cfg, &err)) {
    Expect(false, "config.json: " + err);
    return;
  }
  Expect(bb::IsQwen3_0_6B(cfg), "the checkpoint is the Qwen3-0.6B body");
  auto tf = bb::TensorFile::Open(dir + "/model.safetensors", &err);
  if (!tf) {
    Expect(false, "model.safetensors: " + err);
    return;
  }
  const bool has_head = tf->Has("lm_head.weight");
  Expect(has_head && tf->Shape("lm_head.weight") ==
                         std::vector<std::uint64_t>{151936, 1024},
         "lm_head.weight is stored separately, [151936, 1024]");
  for (const bool prefer : {false, true}) {
    hp::OutputHead head;
    if (!hp::ChooseOutputHead(cfg, has_head, prefer, &head, &err)) {
      Expect(false, "output head: " + err);
      continue;
    }
    const hp::WeightPlan plan = hp::PlanWeights(cfg, head);
    std::size_t ok = 0;
    std::string bad;
    std::set<std::string> planned;
    for (const auto& c : plan.copies) {
      planned.insert(c.tensor);
      if (tf->Has(c.tensor) && tf->Shape(c.tensor) == c.shape)
        ++ok;
      else if (bad.empty())
        bad = c.tensor;
    }
    Expect(ok == plan.copies.size(),
           "every planned tensor exists with the planned shape (" +
               std::to_string(ok) + "/" + std::to_string(plan.copies.size()) +
               (prefer ? ", lm_head preferred" : ", tied") + ")" +
               (bad.empty() ? "" : "; first mismatch " + bad));
    std::size_t unplanned = 0;
    for (const auto& n : tf->Names())
      if (planned.count(n) == 0)
        ++unplanned;
    Expect(unplanned == (head.stored ? 0U : 1U),
           std::string("tensors the plan leaves out: ") +
               std::to_string(unplanned) +
               (head.stored ? " (none)" : " (lm_head.weight, tied)"));
    // BF16 and readable at the planned shape (the loader reads exactly this).
    bool bf16 = true;
    try {
      (void)tf->ReadBf16("model.layers.27.self_attn.k_norm.weight", {128});
      (void)tf->ReadBf16("model.norm.weight", {1024});
    } catch (const std::exception&) {
      bf16 = false;
    }
    Expect(bf16, "norm tensors read as BF16 at the planned shapes");
  }
  std::printf("checkpoint: %zu tensors\n", tf->Names().size());
}

void TestBoundary() {
  const std::vector<std::vector<std::int32_t>> pre = {{1, 2, 3}, {1, 2, 3, 4, 5},
                                                      {}};
  const std::vector<std::int32_t> a = {1, 2, 3, 4, 5, 6}, b = {1, 2, 3, 9},
                                  c = {1, 2}, d = {7, 1, 2, 3};
  Expect(hp::BoundaryOf(a, pre) == 5, "boundary: the longest matching prefix");
  Expect(hp::BoundaryOf(b, pre) == 3, "boundary: a shorter prefix matches");
  Expect(hp::BoundaryOf(c, pre) == 0, "boundary: none for a shorter sequence");
  Expect(hp::BoundaryOf(d, pre) == 0, "boundary: none when it starts elsewhere");
  const std::vector<std::int32_t> e = {1, 2, 3, 4, 5};
  Expect(hp::BoundaryOf(e, pre) == 5,
         "boundary: equal to the whole sequence (the caller only shares a "
         "prefix shorter than the sequence)");
}

void TestSlots() {
  // keep_last == 1 is the donor's pair_slots.
  Expect(hp::SeqSlots({100, 0}, 0, 1, true) == 128 &&
             hp::SeqSlots({100, 0}, 0, 1, false) == 128,
         "slots: aligned(len) without a boundary");
  Expect(hp::SeqSlots({100, 40}, 0, 1, true) == 64 + 128,
         "slots: aligned(boundary) + aligned(len) when the boundary splits");
  Expect(hp::SeqSlots({100, 40}, 40, 1, true) == 128,
         "slots: aligned(len) with a shared prefix");
  Expect(hp::SeqSlots({100, 100}, 0, 1, true) == 128,
         "slots: a boundary equal to the length does not split");
  // Several kept rows each own aligned(p + 1) in the trimmed layer.
  Expect(hp::SeqSlots({33, 0}, 0, 3, true) == 32 + 32 + 64 &&
             hp::SeqSlots({33, 0}, 0, 3, false) == 64,
         "slots: three kept rows of a 33-token sequence own 128 trimmed slots");
  Expect(hp::SeqSlots({300, 267}, 267, 3, true) == 3 * 320,
         "slots: guard shape (300 tokens, preamble 267 shared, 3 kept rows)");
}

void TestMicroBatches() {
  std::vector<hp::SeqShape> s(10, hp::SeqShape{300, 0});
  auto mb = hp::PlanMicroBatches(s, 0, 3, true, 1000, 1u << 20);
  bool cover = true;
  std::size_t next = 0;
  for (const auto& [a, b] : mb) {
    cover = cover && a == next && b > a;
    std::size_t tok = 0;
    for (std::size_t i = a; i < b; ++i)
      tok += s[i].len;
    cover = cover && (tok <= 1000 || b - a == 1);
    next = b;
  }
  Expect(cover && next == s.size() && mb.size() == 4,
         "micro-batches: consecutive, cover all, 3 x 300 tokens within 1000");
  s[4].len = 5000;
  mb = hp::PlanMicroBatches(s, 0, 3, true, 1000, 1u << 20);
  bool alone = false;
  for (const auto& [a, b] : mb)
    alone = alone || (a == 4 && b == 5);
  Expect(alone, "micro-batches: a sequence over the token budget runs alone");
  // The shared prefix counts once.
  std::vector<hp::SeqShape> g(6, hp::SeqShape{300, 267});
  mb = hp::PlanMicroBatches(g, 267, 3, true, 267 + 6 * 33, 1u << 20);
  Expect(mb.size() == 1, "micro-batches: the shared prefix is counted once");
  mb = hp::PlanMicroBatches(g, 267, 3, true, 1u << 20,
                            Aligned(267) + 2 * hp::SeqSlots(g[0], 267, 3, true));
  Expect(mb.size() == 3, "micro-batches: the slot budget splits as the donor's");
  std::vector<hp::SeqShape> none;
  Expect(hp::PlanMicroBatches(none, 0, 1, true, 10, 10).empty(),
         "micro-batches: none for no sequences");
}

// Every query of `specs` reads, for key position p in 0..its position, the
// packed row `row_of(seq, p)`; `query_seq_pos(q)` gives a query's sequence
// and position.
template <class RowOf, class QueryOf>
bool KeysExact(const std::vector<hp::k::SeqSpec>& specs, int rows,
               RowOf row_of, QueryOf query_of, std::string* why) {
  std::vector<hp::rra::SeqSpec> sp;
  for (const auto& s : specs)
    sp.push_back({s.q_row0, s.q_count, s.first_pos, s.pre_len, s.own_row,
                  s.pre_row0});
  const hp::rra::Plan pl = hp::rra::BuildPlan(sp);
  const hp::k::AttnPlan ap = hp::k::BuildAttnPlan(specs, rows);
  // BuildAttnPlan is the same plan in the kernels' layout.
  if (ap.ntiles != pl.tiles.size() || ap.nkt != pl.nkt ||
      ap.q_row_slot != pl.q_row_slot) {
    *why = "AttnPlan differs from rra::BuildPlan";
    return false;
  }
  for (std::size_t t = 0; t < pl.tiles.size(); ++t)
    if (ap.tiles[4 * t] != pl.tiles[t].q_begin ||
        ap.tiles[4 * t + 1] != pl.tiles[t].q_count ||
        ap.tiles[4 * t + 2] != pl.tiles[t].slot_base ||
        ap.tiles[4 * t + 3] != pl.tiles[t].pos0) {
      *why = "tile words differ";
      return false;
    }
  // Row -> slots CSR is the inverse of slot -> row.
  for (int r = 0; r < rows; ++r)
    for (int i = ap.row_slot_off[static_cast<std::size_t>(r)];
         i < ap.row_slot_off[static_cast<std::size_t>(r) + 1]; ++i)
      if (pl.slot_row[static_cast<std::size_t>(
              ap.row_slots[static_cast<std::size_t>(i)])] != r) {
        *why = "row->slot CSR is not the inverse";
        return false;
      }
  std::set<int> queries;
  for (const auto& t : pl.tiles)
    for (std::uint32_t i = 0; i < t.q_count; ++i) {
      const int q = static_cast<int>(t.q_begin + i);
      const int pos = static_cast<int>(t.pos0 + i);
      if (!queries.insert(q).second) {
        *why = "query " + std::to_string(q) + " in two tiles";
        return false;
      }
      const auto [seq, qpos] = query_of(q);
      if (qpos != pos) {
        *why = "query " + std::to_string(q) + " at position " +
               std::to_string(pos) + ", expected " + std::to_string(qpos);
        return false;
      }
      for (int p = 0; p <= pos; ++p) {
        const int want = row_of(seq, p);
        const int got = pl.slot_row[t.slot_base + static_cast<std::size_t>(p)];
        if (got != want) {
          *why = "query " + std::to_string(q) + " key " + std::to_string(p) +
                 " reads row " + std::to_string(got) + ", expected " +
                 std::to_string(want);
          return false;
        }
      }
    }
  return true;
}

void CheckLayout(const std::string& name, const std::vector<hp::SeqShape>& s,
                 int shared, int keep_last) {
  const hp::ForwardLayout lay = hp::PlanForward(s, shared, keep_last, true);
  int T = shared;
  for (const auto& x : s)
    T += static_cast<int>(x.len) - shared;
  bool ok = lay.rows == T &&
            lay.keep_row.size() == s.size() * static_cast<std::size_t>(keep_last);
  // Positions of every packed row, and the kept rows.
  auto row_of = [&](int seq, int p) {
    return p < shared ? p : lay.seq_off[static_cast<std::size_t>(seq)] + (p - shared);
  };
  for (std::size_t i = 0; ok && i < s.size(); ++i)
    for (int j = 0; j < keep_last; ++j) {
      const std::size_t r = i * static_cast<std::size_t>(keep_last) +
                            static_cast<std::size_t>(j);
      const int p = static_cast<int>(s[i].len) - keep_last + j;
      ok = ok && lay.keep_pos[r] == p &&
           lay.keep_row[r] == row_of(static_cast<int>(i), p);
    }
  Expect(ok, name + ": packed rows and kept rows");
  std::string why;
  // Full plan: query q is packed row q.
  auto full_query = [&](int q) {
    return std::make_pair(static_cast<int>(lay.row_seq[static_cast<std::size_t>(q)]),
                          static_cast<int>(lay.row_pos[static_cast<std::size_t>(q)]));
  };
  bool full = KeysExact(lay.full, T, row_of, full_query, &why);
  std::set<int> covered;
  for (const auto& sp : lay.full)
    for (int i = 0; i < sp.q_count; ++i)
      covered.insert(sp.q_row0 + i);
  full = full && static_cast<int>(covered.size()) == T;
  Expect(full, name + ": full layers, every row a query over its own keys" +
                   (why.empty() ? "" : " (" + why + ")"));
  why.clear();
  // Trimmed last layer: query r is kept row r.
  auto trim_query = [&](int q) {
    return std::make_pair(q / keep_last,
                          static_cast<int>(lay.keep_pos[static_cast<std::size_t>(q)]));
  };
  const bool trim =
      lay.trim.size() == lay.keep_row.size() &&
      KeysExact(lay.trim, T, row_of, trim_query, &why);
  Expect(trim, name + ": trimmed last layer, one query per kept row" +
                   (why.empty() ? "" : " (" + why + ")"));
  // Boundary split: with no shared prefix a sequence with 0 < b < len is two
  // attention sequences whose first ends at b (canonical tiling).
  if (shared == 0) {
    std::size_t expect = 0;
    for (const auto& x : s)
      expect += x.boundary > 0 && x.boundary < x.len ? 2 : 1;
    Expect(lay.full.size() == expect,
           name + ": split at each canonical boundary");
  } else {
    Expect(lay.full.size() == s.size() + 1 && lay.full[0].q_count == shared,
           name + ": the shared prefix is one attention sequence");
  }
  const hp::k::AttnPlan fp = hp::k::BuildAttnPlan(lay.full, T);
  const hp::k::AttnPlan tp = hp::k::BuildAttnPlan(lay.trim, T);
  const hp::ActivationCounts c = hp::CountActivations(
      T, static_cast<int>(lay.keep_row.size()), fp, tp, 3);
  Expect(c.resid == static_cast<std::size_t>(T) * 1056 &&
             c.hidden == lay.keep_row.size() * 1024 &&
             c.logits == lay.keep_row.size() * 3 && c.Bytes() > 0,
         name + ": activation counts (" + std::to_string(c.Bytes()) +
             " bytes)");
}

void TestLayouts() {
  CheckLayout("one sequence, no boundary", {{40, 0}}, 0, 1);
  CheckLayout("guard prompt mode", {{230, 201}, {250, 201}, {300, 201}}, 0, 3);
  CheckLayout("guard shared preamble", {{230, 201}, {250, 201}, {300, 201}},
              201, 3);
  CheckLayout("mixed boundaries", {{300, 267}, {20, 0}, {230, 201}, {64, 64}},
              0, 3);
  CheckLayout("decode step (one kept row, shared)", {{280, 267}, {290, 267}},
              267, 1);
  CheckLayout("kept rows straddle the boundary", {{35, 33}, {40, 33}}, 0, 3);
  bool threw = false;
  try {
    (void)hp::PlanForward(std::vector<hp::SeqShape>{{268, 267}}, 267, 3, true);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "layout: a shared prefix must leave keep_last own rows");
  threw = false;
  try {
    (void)hp::PlanForward(std::vector<hp::SeqShape>{{300, 201}}, 267, 1, true);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "layout: a shared prefix must be the sequence's boundary");
  threw = false;
  try {
    (void)hp::PlanForward(std::vector<hp::SeqShape>{{2, 0}}, 0, 3, true);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "layout: a sequence shorter than keep_last is refused");
  const hp::ForwardLayout untrimmed =
      hp::PlanForward(std::vector<hp::SeqShape>{{100, 0}}, 0, 2, false);
  Expect(untrimmed.trim.empty(), "layout: no trimmed plan when trim is off");
}

void TestSharedValid() {
  const std::vector<std::vector<std::int32_t>> seqs = {{1, 2, 3, 4, 5},
                                                       {1, 2, 3, 6, 7, 8}};
  std::vector<hp::SeqShape> sh = {{5, 3}, {6, 3}};
  Expect(hp::SharedPrefixValid(seqs, sh, 3, 2), "shared prefix: valid");
  Expect(!hp::SharedPrefixValid(seqs, sh, 3, 3),
         "shared prefix: too few own rows for keep_last");
  sh[1].boundary = 0;
  Expect(!hp::SharedPrefixValid(seqs, sh, 3, 1),
         "shared prefix: refused when a boundary differs");
  const std::vector<std::vector<std::int32_t>> other = {{1, 2, 3, 4},
                                                        {1, 9, 3, 4}};
  const std::vector<hp::SeqShape> sh2 = {{4, 3}, {4, 3}};
  Expect(!hp::SharedPrefixValid(other, sh2, 3, 1),
         "shared prefix: refused when the tokens differ");
}

void TestDeviceEstimate() {
  // The default budgets (EngineOptions) with the guard's three label ids:
  // the device bytes the engine allocates for its largest forward.
  const int rows = 49152;
  const int seqs = rows / 300;
  std::vector<hp::SeqShape> s(static_cast<std::size_t>(seqs),
                              hp::SeqShape{300, 201});
  const hp::ForwardLayout lay = hp::PlanForward(s, 0, 3, true);
  const hp::k::AttnPlan fp = hp::k::BuildAttnPlan(lay.full, lay.rows);
  const hp::k::AttnPlan tp = hp::k::BuildAttnPlan(lay.trim, lay.rows);
  const hp::ActivationCounts c = hp::CountActivations(
      lay.rows, static_cast<int>(lay.keep_row.size()), fp, tp, 3);
  hp::OutputHead head;
  const std::uint64_t w = hp::PlanWeights(Qwen3_0_6B(true), head).bytes;
  const double gib = 1024.0 * 1024.0 * 1024.0;
  std::printf("device estimate: weights %.3f GiB, activations %.3f GiB for %d "
              "rows (%d sequences of 300 tokens, 3 kept rows each)\n",
              static_cast<double>(w) / gib,
              static_cast<double>(c.Bytes()) / gib, lay.rows, seqs);
  Expect(static_cast<double>(w + c.Bytes()) / gib < 6.0,
         "device estimate under 6 GiB at the default token budget");
}

}  // namespace

int main(int argc, char** argv) {
  std::string model;
  if (const char* env = std::getenv("GUFO_QWEN3_GUARD_GEN_MODEL"))
    model = env;
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--model")
      model = argv[++i];
  TestConstants();
  TestOutputHead();
  TestWeightPlan();
  TestBoundary();
  TestSlots();
  TestMicroBatches();
  TestLayouts();
  TestSharedValid();
  TestDeviceEstimate();
  if (!model.empty())
    TestCheckpoint(model);
  else
    std::printf("SKIP  checkpoint header (no GUFO_QWEN3_GUARD_GEN_MODEL)\n");
  std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
