// rr_plan.hpp: the host half of rr_attn.hpp and rr_kvprep.hpp (the attention
// plan: sequences -> slot space, tile table, slot -> row map, and its row ->
// slots CSR). Host code only, so the planner compiles and is tested without
// HIP (tests/hip_plan_test.cpp).
//
// Moved verbatim from gufo src/models/qwen3_reranker/hip/rr_attn.hpp (Tile,
// kTilesPerBlock, SeqSpec, Plan, BuildPlan) and rr_kvprep.hpp (RowSlots,
// BuildRowSlots) at 06aea4c2 (v0.41.0, MIT, Copyright (c) 2026 gufo
// contributors); only the namespace changed. UPSTREAM.md lists every change.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gufo::models::qwen3_guard::backbone::hip::rra {
struct Tile {
  uint32_t q_begin, q_count, slot_base, pos0;
};
constexpr int kTilesPerBlock =
    2;  // tiles (16 queries each) per block; 4 measured no faster
// One sequence of the packed batch. Query rows q_row0 .. q_row0+q_count-1 hold
// positions first_pos .. first_pos+q_count-1. Key position p (0 .. total_len-1)
// lives in packed K/V row pre_row0 + p when p < pre_len (the pair's own prefix
// rows, or the shared prefix stored once at rows 0..pre_len-1), else in row
// own_row + (p - pre_len). total_len = first_pos + q_count. (A prefix-only
// sequence: pre_len = 0, own_row = 0.)
struct SeqSpec {
  int q_row0, q_count, first_pos, pre_len, own_row;
  int pre_row0 = 0;
};
struct Plan {
  std::vector<Tile> tiles;
  std::vector<int32_t> slot_row;
  uint32_t nkt = 0;
  std::vector<int32_t>
      q_row_slot; /* query row -> tile*16 + i (Q fragment layout), -1 if none */
};
inline Plan BuildPlan(const std::vector<SeqSpec>& seqs,
                      int tiles_per_block = kTilesPerBlock) {
  Plan pl;
  uint32_t slot = 0;
  for (const auto& s : seqs) {
    const int total = s.first_pos + s.q_count;
    const uint32_t span = ((total + 31) / 32) * 32;
    pl.slot_row.resize(slot + span, -1);
    for (int p = 0; p < total; ++p)
      pl.slot_row[slot + p] =
          p < s.pre_len ? s.pre_row0 + p : s.own_row + (p - s.pre_len);
    const size_t first = pl.tiles.size();
    for (int i0 = 0; i0 < s.q_count; i0 += 16)
      pl.tiles.push_back({(uint32_t)(s.q_row0 + i0),
                          (uint32_t)std::min(16, s.q_count - i0), slot,
                          (uint32_t)(s.first_pos + i0)});
    while ((pl.tiles.size() - first) % tiles_per_block)
      pl.tiles.push_back(
          {(uint32_t)s.q_row0, 0u, slot,
           (uint32_t)s.first_pos});  // pad: the staged kernel works on groups
                                     // of tiles_per_block tiles of one sequence
    std::reverse(pl.tiles.begin() + first,
                 pl.tiles.end());  // sequence-major (L2 locality), heavy-first
                                   // inside a sequence
    slot += span;
  }
  pl.nkt = slot / 16;
  int maxq = 0;
  for (const auto& s : seqs)
    maxq = std::max(maxq, s.q_row0 + s.q_count);
  pl.q_row_slot.assign(maxq, -1);
  for (size_t t = 0; t < pl.tiles.size(); ++t)
    for (uint32_t i = 0; i < pl.tiles[t].q_count; ++i)
      pl.q_row_slot[pl.tiles[t].q_begin + i] = (int32_t)(t * 16 + i);
  return pl;
}
// Host: invert the plan's slot -> row map into a row -> slots CSR (rows =
// number of packed K/V rows).
struct RowSlots {
  std::vector<int32_t> off, slots;
};
inline RowSlots BuildRowSlots(const std::vector<int32_t>& slot_row, int rows) {
  RowSlots rs;
  rs.off.assign(rows + 1, 0);
  for (int32_t r : slot_row)
    if (r >= 0)
      rs.off[r + 1]++;
  for (int i = 0; i < rows; ++i)
    rs.off[i + 1] += rs.off[i];
  rs.slots.resize(rs.off[rows]);
  std::vector<int32_t> fill(rs.off.begin(), rs.off.end() - 1);
  for (size_t s = 0; s < slot_row.size(); ++s)
    if (slot_row[s] >= 0)
      rs.slots[fill[slot_row[s]]++] = (int32_t)s;
  return rs;
}
}  // namespace gufo::models::qwen3_guard::backbone::hip::rra
