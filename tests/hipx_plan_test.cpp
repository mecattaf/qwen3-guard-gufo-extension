// CPU test of the sized GPU backend's host planning (src/backbone/hipx:
// shape.hpp, plan.{hpp,cpp}). No GPU and no tensor data: synthetic configs,
// and the config.json and safetensors headers of the real checkpoints when
// GUFO_QWEN3_GUARD_LIBRARY is set. Absent checkpoints are skipped.
//
//   S  shapes: the three size-table shapes are accepted with the expected
//      widths, pitches and group; shapes outside the table, and shapes that
//      break a kernel requirement, are refused with a reason;
//   W  weights: for every shape and head choice every tensor is planned once,
//      every copy fits its buffer, the copies of a buffer tile its rows
//      without overlap, and the device bytes equal an independent count and
//      the literal value computed when this test was written;
//   O  output head: tied (embedding; a stored lm_head.weight is not
//      uploaded), untied (lm_head.weight; refused when missing), none,
//      preferred stored head;
//   R  real checkpoints: every planned tensor exists with the planned shape,
//      and every checkpoint tensor is planned exactly once, except a tied
//      model's lm_head.weight and Stream's guard heads (read on the host);
//   L  row layout: contiguous rows per sequence, positions from 0, kept rows,
//      refusals; forwards of at most 4096 rows split between sequences, a
//      longer sequence alone; a sequence's rows are the same whatever its
//      neighbours;
//   B  workspace and total device bytes at 4096 rows; the RoPE table.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/hipx/plan.hpp"
#include "src/backbone/hipx/shape.hpp"
#include "src/backbone/weight_set.hpp"

namespace bb = gufo::models::qwen3_guard::backbone;
namespace hx = gufo::models::qwen3_guard::backbone::hipx;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

bb::Config MakeConfig(int layers, int hidden, int heads, int kv, int inter,
                      bool tied) {
  bb::Config c;
  c.layers = layers;
  c.hidden = hidden;
  c.heads = heads;
  c.kv_heads = kv;
  c.head_dim = 128;
  c.inter = inter;
  c.vocab = 151936;
  c.max_positions = 40960;
  c.tied = tied;
  c.architectures = {"Qwen3ForCausalLM"};
  return c;
}

// Device bytes counted independently of PlanWeights.
std::uint64_t ExpectedBytes(const bb::Config& c, bool stored_head) {
  using U = std::uint64_t;
  const U H = static_cast<U>(c.hidden), I = static_cast<U>(c.inter),
          V = static_cast<U>(c.vocab), D = static_cast<U>(c.head_dim),
          QW = static_cast<U>(c.heads) * D, KW = static_cast<U>(c.kv_heads) * D;
  U e = V * H + H + (stored_head ? V * H : 0);
  const U per = 2 * H + 2 * D + (QW + 2 * KW) * (H + 64) + H * (QW + 64) +
                2 * I * (H + 64) + H * (I + 64);
  e += static_cast<U>(c.layers) * per;
  return 2 * e + (D / 2) * 4;
}

std::string Gb(std::uint64_t b) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.3f GB", static_cast<double>(b) / 1e9);
  return buf;
}

// W: the plan's structure for one shape and head.
void CheckPlan(const std::string& name, const bb::Config& cfg,
               const hx::Shape& s, const hx::HeadChoice& head) {
  const hx::WeightPlan p = hx::PlanWeights(s, head);
  const bool stored = head.kind == hx::HeadKind::kStored;
  std::set<std::string> names;
  bool once = true;
  for (const auto& c : p.copies)
    once = once && names.insert(c.tensor).second;
  const std::size_t tensors =
      2 + (stored ? 1 : 0) + 11 * static_cast<std::size_t>(s.layers);
  Expect(once && p.copies.size() == tensors,
         name + ": " + std::to_string(p.copies.size()) +
             " tensors planned, each once (expected " +
             std::to_string(tensors) + ")");
  Expect(p.buffers.size() ==
             2 + (stored ? 1 : 0) + 8 * static_cast<std::size_t>(s.layers),
         name + ": one buffer per weight matrix or vector");
  // Copies fit their buffers and tile them: per buffer, rows covered once.
  std::map<std::pair<int, int>, const hx::BufferPlan*> bufs;
  for (const auto& b : p.buffers)
    bufs[{static_cast<int>(b.buf), b.layer}] = &b;
  std::map<std::pair<int, int>, std::vector<std::pair<std::uint64_t, std::uint64_t>>>
      spans;
  bool fit = true;
  for (const auto& c : p.copies) {
    const auto it = bufs.find({static_cast<int>(c.buf), c.layer});
    if (it == bufs.end()) {
      fit = false;
      continue;
    }
    const hx::BufferPlan& b = *it->second;
    std::uint64_t elems = 1;
    for (const auto d : c.shape)
      elems *= d;
    fit = fit && c.ld == b.ld && c.cols <= b.ld && c.row0 + c.rows <= b.rows &&
          elems == c.rows * c.cols && (c.ld == c.cols || b.pitched);
    spans[{static_cast<int>(c.buf), c.layer}].push_back({c.row0, c.rows});
  }
  bool tiled = true;
  for (auto& [key, v] : spans) {
    std::sort(v.begin(), v.end());
    std::uint64_t at = 0;
    for (const auto& [r0, n] : v) {
      tiled = tiled && r0 == at;
      at = r0 + n;
    }
    tiled = tiled && at == bufs[key]->rows;
  }
  Expect(fit, name + ": every copy fits its buffer at its pitch");
  Expect(tiled, name + ": the copies of each buffer cover its rows once, "
                       "in order (q|k|v and gate|up stacked)");
  // Pitches: k + 64 for every GEMM operand.
  bool pitches = true;
  for (const auto& b : p.buffers) {
    switch (b.buf) {
      case hx::Buf::kQkv:
        pitches = pitches && b.rows == static_cast<std::uint64_t>(s.QkvWidth()) &&
                  b.ld == static_cast<std::uint64_t>(s.hidden + 64);
        break;
      case hx::Buf::kO:
        pitches = pitches && b.rows == static_cast<std::uint64_t>(s.hidden) &&
                  b.ld == static_cast<std::uint64_t>(s.QWidth() + 64);
        break;
      case hx::Buf::kGateUp:
        pitches = pitches && b.rows == 2 * static_cast<std::uint64_t>(s.inter) &&
                  b.ld == static_cast<std::uint64_t>(s.hidden + 64);
        break;
      case hx::Buf::kDown:
        pitches = pitches && b.rows == static_cast<std::uint64_t>(s.hidden) &&
                  b.ld == static_cast<std::uint64_t>(s.inter + 64);
        break;
      default:
        pitches = pitches && !b.pitched;
        break;
    }
  }
  Expect(pitches, name + ": GEMM weights at row pitch k + 64, vectors packed");
  const std::uint64_t want = ExpectedBytes(cfg, stored);
  Expect(p.Bytes() == want, name + ": device weight bytes " +
                                std::to_string(p.Bytes()) + " (" + Gb(p.Bytes()) +
                                ") equal the independent count " +
                                std::to_string(want));
}

struct Real {
  const char* id;
  bool output_head;
  hx::HeadKind head;
  const char* size;
  std::uint64_t bytes;  // computed when this test was written
};

}  // namespace

int main() {
  // S: shapes.
  struct Table {
    const char* size;
    bb::Config cfg;
    int group, qkv, ldh, ldq, ldi;
  };
  const Table table[] = {
      {"0.6b", MakeConfig(28, 1024, 16, 8, 3072, true), 2, 4096, 1088, 2112, 3136},
      {"4b", MakeConfig(36, 2560, 32, 8, 9728, true), 4, 6144, 2624, 4160, 9792},
      {"8b", MakeConfig(36, 4096, 32, 8, 12288, false), 4, 6144, 4160, 4160,
       12352},
  };
  for (const Table& t : table) {
    hx::Shape s;
    std::string why;
    const bool ok = hx::MakeShape(t.cfg, &s, &why);
    Expect(ok && s.size == t.size && s.Group() == t.group &&
               s.QkvWidth() == t.qkv && s.LdH() == t.ldh && s.LdQ() == t.ldq &&
               s.LdI() == t.ldi && s.tied == t.cfg.tied,
           std::string("S ") + t.size + " accepted: group " +
               std::to_string(s.Group()) + ", qkv " +
               std::to_string(s.QkvWidth()) + ", pitches " +
               std::to_string(s.LdH()) + "/" + std::to_string(s.LdQ()) + "/" +
               std::to_string(s.LdI()) + (ok ? "" : " (" + why + ")"));
  }
  {
    struct Bad {
      const char* what;
      bb::Config cfg;
      const char* needle;
    };
    bb::Config hd64 = MakeConfig(36, 2560, 32, 8, 9728, true);
    hd64.head_dim = 64;
    const Bad bad[] = {
        {"16 layers", MakeConfig(16, 2560, 32, 8, 9728, true), "size table"},
        {"Qwen3-1.7B (28 x 2048)", MakeConfig(28, 2048, 16, 8, 6144, true),
         "size table"},
        {"head_dim 64", hd64, "size table"},
    };
    for (const Bad& b : bad) {
      hx::Shape s;
      std::string why;
      const bool ok = hx::MakeShape(b.cfg, &s, &why);
      Expect(!ok && why.find(b.needle) != std::string::npos,
             std::string("S refused: ") + b.what + " (" + why + ")");
    }
    // The kernel requirements on their own (shapes outside the table).
    bb::Config c = MakeConfig(36, 2560, 32, 8, 9728, true);
    std::string why;
    bool ok = hx::MeetsKernelRequirements(c, &why);
    Expect(ok, "S the 4B shape meets the kernel requirements");
    c.head_dim = 64;
    ok = !hx::MeetsKernelRequirements(c, &why) && why.find("128") != std::string::npos;
    Expect(ok, "S head_dim 64 refused by the kernels: " + why);
    c = MakeConfig(36, 2560, 24, 8, 9728, true);
    ok = !hx::MeetsKernelRequirements(c, &why) && why.find("3 query heads") != std::string::npos;
    Expect(ok, "S 3 query heads per K/V head refused: " + why);
    c = MakeConfig(36, 2560, 32, 8, 9720, true);
    ok = !hx::MeetsKernelRequirements(c, &why);
    Expect(ok, "S intermediate 9720 refused (gate|up 19440 rows, not a multiple of 128): " + why);
    c = MakeConfig(36, 2496, 32, 8, 9728, true);
    ok = !hx::MeetsKernelRequirements(c, &why);
    Expect(ok, "S hidden 2496 refused (not a multiple of 128): " + why);
  }

  // O: output head choice.
  {
    hx::Shape tied, untied;
    std::string why;
    (void)hx::MakeShape(table[1].cfg, &tied, &why);
    (void)hx::MakeShape(table[2].cfg, &untied, &why);
    hx::HeadChoice h;
    bool ok = hx::ChooseHead(tied, true, true, false, &h, &why) &&
              h.kind == hx::HeadKind::kEmbedding &&
              h.describe.find("not uploaded") != std::string::npos;
    Expect(ok, "O tied with a stored lm_head: the embedding (" + h.describe + ")");
    ok = hx::ChooseHead(tied, true, false, false, &h, &why) &&
         h.kind == hx::HeadKind::kEmbedding;
    Expect(ok, "O tied without lm_head: the embedding (" + h.describe + ")");
    ok = hx::ChooseHead(tied, true, true, true, &h, &why) && h.kind == hx::HeadKind::kStored;
    Expect(ok, "O tied, stored head preferred: " + h.describe);
    ok = hx::ChooseHead(untied, true, true, false, &h, &why) &&
         h.kind == hx::HeadKind::kStored && h.describe == "lm_head.weight";
    Expect(ok, "O untied: " + h.describe);
    why.clear();
    ok = !hx::ChooseHead(untied, true, false, false, &h, &why) &&
         why.find("lm_head.weight") != std::string::npos;
    Expect(ok, "O untied without lm_head.weight refused: " + why);
    ok = hx::ChooseHead(untied, false, false, false, &h, &why) &&
         h.kind == hx::HeadKind::kNone && h.describe == "none";
    Expect(ok, "O output_head false: none, even untied without lm_head");
  }

  // W: every shape with every head kind.
  for (const Table& t : table) {
    hx::Shape s;
    std::string why;
    (void)hx::MakeShape(t.cfg, &s, &why);
    for (const hx::HeadKind k :
         {hx::HeadKind::kNone, hx::HeadKind::kEmbedding, hx::HeadKind::kStored}) {
      hx::HeadChoice h;
      h.kind = k;
      CheckPlan(std::string("W ") + t.size +
                    (k == hx::HeadKind::kStored
                         ? " stored head"
                         : (k == hx::HeadKind::kNone ? " no head" : " tied head")),
                t.cfg, s, h);
    }
  }
  {
    // Literal values (computed by hand when this test was written).
    hx::Shape s4, s8;
    std::string why;
    (void)hx::MakeShape(table[1].cfg, &s4, &why);
    (void)hx::MakeShape(table[2].cfg, &s8, &why);
    hx::HeadChoice emb{hx::HeadKind::kEmbedding, ""}, st{hx::HeadKind::kStored, ""},
        none{hx::HeadKind::kNone, ""};
    Expect(hx::PlanWeights(s4, emb).Bytes() == 8186494208ULL,
           "W 4B tied head: 8186494208 bytes on the device");
    Expect(hx::PlanWeights(s8, st).Bytes() == 16560777472ULL,
           "W 8B stored head: 16560777472 bytes on the device");
    Expect(hx::PlanWeights(s8, none).Bytes() == 15316117760ULL,
           "W 8B no head: 15316117760 bytes on the device");
  }

  // R: the real checkpoints (headers only).
  if (const char* env = std::getenv("GUFO_QWEN3_GUARD_LIBRARY");
      env != nullptr && *env != '\0') {
    const std::string lib = env;
    const Real reals[] = {
        {"gufoext-qwen3guard-gen-0.6b", true, hx::HeadKind::kEmbedding, "0.6b",
         1236140288ULL},
        {"gufoext-qwen3guard-gen-4b", true, hx::HeadKind::kEmbedding, "4b",
         8186494208ULL},
        {"gufoext-qwen3guard-gen-8b", true, hx::HeadKind::kStored, "8b",
         16560777472ULL},
        {"gufoext-qwen3guard-stream-4b", false, hx::HeadKind::kNone, "4b",
         8186494208ULL},
        {"gufoext-qwen3guard-stream-8b", false, hx::HeadKind::kNone, "8b",
         15316117760ULL},
        {"gufoext-qwen3-4b-saferl", true, hx::HeadKind::kEmbedding, "4b",
         8186494208ULL},
    };
    int seen = 0;
    for (const Real& r : reals) {
      const std::string dir = lib + "/" + r.id;
      if (!std::filesystem::exists(dir + "/config.json") ||
          !bb::WeightSet::Present(dir)) {
        std::printf("SKIP  R %s: not present under %s\n", r.id, lib.c_str());
        continue;
      }
      ++seen;
      bb::Config cfg;
      std::string err;
      hx::Shape s;
      if (!bb::ReadConfig(dir, &cfg, &err) || !hx::MakeShape(cfg, &s, &err)) {
        Expect(false, std::string("R ") + r.id + ": shape: " + err);
        continue;
      }
      auto ws = bb::WeightSet::Open(dir, &err);
      if (!ws) {
        Expect(false, std::string("R ") + r.id + ": weights: " + err);
        continue;
      }
      hx::HeadChoice head;
      const bool chose = hx::ChooseHead(s, r.output_head, ws->Has("lm_head.weight"),
                                        false, &head, &err);
      Expect(chose && head.kind == r.head && s.size == r.size,
             std::string("R ") + r.id + ": size " + s.size + ", " +
                 std::to_string(ws->ShardCount()) + " shard(s), head " +
                 head.describe);
      const hx::WeightPlan p = hx::PlanWeights(s, head);
      bool shapes = true;
      std::string first_bad;
      std::set<std::string> planned;
      for (const auto& c : p.copies) {
        planned.insert(c.tensor);
        if (ws->Shape(c.tensor) != c.shape) {
          shapes = false;
          if (first_bad.empty())
            first_bad = c.tensor;
        }
      }
      Expect(shapes, std::string("R ") + r.id +
                         ": every planned tensor exists with the planned shape" +
                         (first_bad.empty() ? "" : " (not " + first_bad + ")"));
      std::size_t host_side = 0, unused_head = 0, unplanned = 0;
      std::string stray;
      for (const std::string& name : ws->Names()) {
        if (planned.count(name) != 0)
          continue;
        if (name == "lm_head.weight" && head.kind != hx::HeadKind::kStored)
          ++unused_head;
        else if (name.rfind("model.", 0) != 0 && !r.output_head)
          ++host_side;  // Stream's guard heads (src/stream/heads.cpp)
        else {
          ++unplanned;
          if (stray.empty())
            stray = name;
        }
      }
      Expect(unplanned == 0 &&
                 planned.size() + host_side + unused_head == ws->Names().size(),
             std::string("R ") + r.id + ": " + std::to_string(planned.size()) +
                 " tensors uploaded once each, " + std::to_string(unused_head) +
                 " unused stored lm_head, " + std::to_string(host_side) +
                 " host-side heads, nothing else" +
                 (stray.empty() ? "" : " (stray " + stray + ")"));
      Expect(p.Bytes() == r.bytes && p.Bytes() == ExpectedBytes(cfg, head.kind == hx::HeadKind::kStored),
             std::string("R ") + r.id + ": " + std::to_string(p.Bytes()) +
                 " weight bytes on the device (" + Gb(p.Bytes()) + ")");
      if (std::string(r.id) == "gufoext-qwen3guard-stream-8b") {
        hx::HeadChoice h2;
        std::string why;
        const bool refused = !hx::ChooseHead(s, true, ws->Has("lm_head.weight"), false, &h2, &why);
        Expect(refused, "R Stream-8B with an output head is refused (untied, no "
                        "lm_head.weight): " + why);
      }
    }
    std::printf("NOTE  %d real checkpoint(s) checked under %s\n", seen, lib.c_str());
  } else {
    std::printf("SKIP  real checkpoints (GUFO_QWEN3_GUARD_LIBRARY unset)\n");
  }

  // L: row layout and forwards.
  {
    const std::vector<hx::SeqRows> seqs = {{5, {4}}, {3, {0, 2}}, {1, {0}}};
    const hx::RowLayout lay = hx::PlanRows(seqs);
    const std::vector<std::int32_t> start = {0, 0, 0, 0, 0, 5, 5, 5, 8};
    const std::vector<std::int32_t> pos = {0, 1, 2, 3, 4, 0, 1, 2, 0};
    const std::vector<std::int32_t> keep = {4, 5, 7, 8};
    Expect(lay.rows == 9 && lay.seq_start == start && lay.pos == pos &&
               lay.keep_row == keep,
           "L three sequences: contiguous rows, positions from 0, kept rows "
           "sequence-major");
    // The same sequence's rows, relative to its first row, whatever its
    // neighbours and its place in the batch.
    const std::vector<hx::SeqRows> other = {{2, {}}, {3, {0, 2}}, {7, {6}}};
    const hx::RowLayout lay2 = hx::PlanRows(other);
    bool same = true;
    for (int i = 0; i < 3; ++i)
      same = same && lay2.seq_start[static_cast<std::size_t>(2 + i)] == 2 &&
             lay2.pos[static_cast<std::size_t>(2 + i)] ==
                 lay.pos[static_cast<std::size_t>(5 + i)];
    Expect(same && lay2.keep_row == std::vector<std::int32_t>({2, 4, 11}),
           "L a sequence's attention range is its own, wherever it is packed");
    auto throws = [](std::vector<hx::SeqRows> v) {
      try {
        (void)hx::PlanRows(v);
      } catch (const std::invalid_argument&) {
        return true;
      }
      return false;
    };
    Expect(throws({{0, {}}}), "L an empty sequence is refused");
    Expect(throws({{4, {2, 1}}}), "L kept rows out of order are refused");
    Expect(throws({{4, {4}}}), "L a kept row past the sequence is refused");
    Expect(throws({{4, {1, 1}}}), "L a repeated kept row is refused");

    const std::vector<hx::SeqRows> lens = {{3000, {}}, {1000, {}}, {200, {}},
                                           {5000, {}}, {10, {}},   {4090, {}},
                                           {6, {}}};
    const auto f = hx::PlanForwards(lens, hx::kMaxForwardRows);
    const std::vector<std::pair<std::size_t, std::size_t>> want = {
        {0, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 7}};
    Expect(f == want,
           "L forwards of at most 4096 rows, split between sequences, the "
           "5000-row sequence alone");
    const auto one = hx::PlanForwards(lens, 1);
    Expect(one.size() == lens.size(), "L max_rows 1: one forward per sequence");
  }

  // B: workspace and totals at 4096 rows; the RoPE table.
  {
    const char* names[] = {"0.6b", "4b", "8b"};
    const std::uint64_t ws_bytes[] = {186236940ULL, 538558476ULL, 706330636ULL};
    for (int i = 0; i < 3; ++i) {
      hx::Shape s;
      std::string why;
      (void)hx::MakeShape(table[i].cfg, &s, &why);
      const hx::Workspace w = hx::CountWorkspace(s, 4096, 4096, 3);
      const std::size_t widest = static_cast<std::size_t>(
          std::max({s.QkvWidth(), 2 * s.inter, s.hidden}));
      Expect(w.big == 4096 * widest && w.Bytes() == ws_bytes[i],
             std::string("B ") + names[i] + " workspace at 4096 rows (all kept, 3 "
                 "head ids): " + std::to_string(w.Bytes()) + " bytes (" +
                 Gb(w.Bytes()) + ")");
    }
    hx::Shape s4, s8;
    std::string why;
    (void)hx::MakeShape(table[1].cfg, &s4, &why);
    (void)hx::MakeShape(table[2].cfg, &s8, &why);
    const hx::HeadChoice emb{hx::HeadKind::kEmbedding, ""},
        st{hx::HeadKind::kStored, ""}, none{hx::HeadKind::kNone, ""};
    const std::uint64_t g4 =
        hx::PlanWeights(s4, emb).Bytes() + hx::CountWorkspace(s4, 4096, 4096, 3).Bytes();
    const std::uint64_t g8 =
        hx::PlanWeights(s8, st).Bytes() + hx::CountWorkspace(s8, 4096, 4096, 3).Bytes();
    const std::uint64_t u8 =
        hx::PlanWeights(s8, none).Bytes() + hx::CountWorkspace(s8, 4096, 4096, 0).Bytes();
    std::printf(
        "NOTE  device bytes at 4096 rows (computed, not measured): Gen-4B, "
        "Stream-4B, SafeRL-4B %s; Gen-8B %s; Stream-8B %s\n",
        Gb(g4).c_str(), Gb(g8).c_str(), Gb(u8).c_str());
    Expect(g4 < 16ULL << 30 && g8 < 28ULL << 30 && u8 < 28ULL << 30,
           "B the kit budgets hold: 4B under 16 GiB, 8B under 28 GiB");

    const std::vector<float> inv = hx::InvFreq(s4);
    bool rope = inv.size() == 64 && inv[0] == 1.0F;
    for (std::size_t i = 0; i < inv.size(); ++i) {
      const float e = static_cast<float>(2 * i) / 128.0F;
      rope = rope && inv[i] == 1.0F / std::pow(1e6F, e);
    }
    Expect(rope, "B RoPE inverse frequencies: the CPU backend's float32 formula");
  }

  std::printf("%s  hipx_plan: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL",
              failures);
  return failures == 0 ? 0 : 1;
}
