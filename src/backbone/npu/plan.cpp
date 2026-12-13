// See plan.hpp. The arithmetic restates gufo src/platform/npu/q8_gemm.cpp and
// bfp_gemm.cpp at 06aea4c2 (MIT, Copyright (c) 2026 gufo contributors); the
// comments name the donor function each block follows.
#include "src/backbone/npu/plan.hpp"

#include <algorithm>
#include <stdexcept>

namespace gufo::models::qwen3_guard::backbone::npu::plan {

int Q8Part::SliceCols(int s) const {
  return std::max(0, std::min(kc * 512, k0 + k - SliceBegin(s)));
}

// Q8Gemm::Impl::Upload: groups of 32768 codes, K slices, output parts.
std::vector<Q8Part> Q8Parts(int n, int k) {
  if (n <= 0 || k <= 0 || k % 32 != 0)
    throw std::invalid_argument("Q8Gemm: k must be a positive multiple of 32");
  std::vector<Q8Part> parts;
  const int group_codes = kQ8Streams * kQ8MaxChunks * 512;
  for (int k0 = 0; k0 < k; k0 += group_codes) {
    Q8Part p;
    p.k0 = k0;
    p.k = std::min(group_codes, k - k0);
    const int chunks = (p.k + 511) / 512;
    p.kp = 1;
    while ((chunks + p.kp - 1) / p.kp > kQ8MaxChunks)
      p.kp *= 2;
    p.kc = (chunks + p.kp - 1) / p.kp;
    const int per_tile = 2 * p.Sets() * 8;
    const int tiles = (n + per_tile - 1) / per_tile;
    p.count = (tiles + kQ8MaxPartTiles - 1) / kQ8MaxPartTiles;
    p.nt = (tiles + p.count - 1) / p.count;
    for (int cnt = p.count + 1; cnt <= std::min(kQ8MaxParts, tiles); ++cnt) {
      const int t = (tiles + cnt - 1) / cnt;
      if (cnt * t < p.count * p.nt)
        p.count = cnt, p.nt = t;
    }
    if (p.count > kQ8MaxParts)
      throw std::invalid_argument("Q8Gemm: too many outputs");
    parts.push_back(p);
  }
  return parts;
}

std::size_t Q8ArenaBytes(int n, int k) {
  std::size_t total = 0;
  for (const Q8Part& p : Q8Parts(n, k))
    total += (p.Bytes() + 4095) / 4096 * 4096;
  return total;
}

// Q8Gemm::Impl::Plan for one call: jobs of up to 8 G rows by as many output
// parts as the C staging holds, grouped into dispatches that fit A and C.
RunCount Q8Run(int n, int k, int rows) {
  RunCount rc;
  if (rows <= 0)
    return rc;
  std::size_t a_words = 0, c_words = 0;
  bool open = false;  // the current dispatch has a job
  auto close = [&] {
    if (open) {
      ++rc.dispatches;
      rc.a_bytes += a_words * 4;
      rc.c_bytes += c_words * 4;
    }
    a_words = c_words = 0;
    open = false;
  };
  for (const Q8Part& p : Q8Parts(n, k)) {
    const int G = std::max(1, std::min(kQ8MaxA / (2 * p.kc), kQ8MaxTiles / p.nt));
    const int copies = p.kp == 1 ? 1 : kQ8Streams;
    for (int r0 = 0; r0 < rows; r0 += 8 * G) {
      const int nr = std::min(8 * G, rows - r0), g = (nr + 7) / 8;
      const std::size_t aw =
          std::size_t(copies) * 2 * std::size_t(g) * std::size_t(p.kc) * kQ8RecWords;
      const int gt = nr == 1 ? (p.nt + 7) / 8 : g * p.nt;
      auto cwords = [&](int parts) {
        return std::size_t(8) * std::size_t(gt) * 4 * kQ8OutWords * std::size_t(parts);
      };
      if (aw * 4 > kQ8ABytes || cwords(1) * 4 > kQ8CBytes)
        throw std::invalid_argument("Q8Gemm: one job exceeds the staging buffers");
      const int per = int(std::min<std::size_t>(std::size_t(p.count),
                                                kQ8CBytes / 4 / cwords(1)));
      for (int p0 = 0; p0 < p.count; p0 += per) {
        const int parts = std::min(per, p.count - p0);
        const std::size_t cw = cwords(parts);
        if ((a_words + aw) * 4 > kQ8ABytes || (c_words + cw) * 4 > kQ8CBytes)
          close();
        a_words += aw;
        c_words += cw;
        open = true;
        ++rc.jobs;
        rc.weight_bytes += std::size_t(kQ8Streams) * std::size_t(parts) *
                           std::size_t(p.Records()) * kQ8Rec;
      }
    }
  }
  close();
  return rc;
}

// BfpGemm Shape and Words.
std::size_t BfpArenaBytes(int n, int k) {
  if (n <= 0 || k <= 0)
    throw std::invalid_argument("BfpGemm: empty matrix");
  const std::size_t kp = std::size_t((k + kBfpKc - 1) / kBfpKc * kBfpKc);
  const std::size_t groups = std::size_t((n + kBfpGroup - 1) / kBfpGroup);
  return groups * 8 * (kp / kBfpKb) * kBfpTileWords * 4;
}

// BfpGemm::Impl::Plan and Add for one call (no batch: the backbone's calls
// are single products).
RunCount BfpRun(int n, int k, int rows, int band) {
  RunCount rc;
  if (rows <= 0)
    return rc;
  if (band != 512 && band != 128)
    throw std::invalid_argument("BfpGemm: bands are 512 or 128 rows");
  const int kp = (k + kBfpKc - 1) / kBfpKc * kBfpKc;
  const int groups = (n + kBfpGroup - 1) / kBfpGroup;
  const int kc = kp / kBfpKc, kb = kp / kBfpKb;
  if (kb > kBfpMaxWrap)
    throw std::invalid_argument("BfpGemm: k is too large");
  const std::size_t strip = std::size_t(band / 4) * kBfpKc / 8 * 9 / 4;
  const int bands_total = (rows + band - 1) / band;
  const int bands_max = std::max(
      1, std::min<int>(kBfpMaxRepeat,
                       int(kBfpABytes / (std::size_t(4) * std::size_t(kc) * strip * 4))));
  std::size_t a_end = 0, c_end = 0;
  int jobs_here = 0;
  auto close = [&] {
    if (jobs_here > 0) {
      ++rc.dispatches;
      rc.a_bytes += a_end * 4;
      rc.c_bytes += c_end * 4;
    }
    a_end = c_end = 0;
    jobs_here = 0;
  };
  for (int bb = 0; bb < bands_total; bb += bands_max) {
    const int bands = std::min(bands_max, bands_total - bb);
    struct Job {
      int ng, nb;
    };
    std::vector<Job> jobs;
    if (bands == 1 || bands <= groups) {
      const int ng_max = std::max(1, std::min(kBfpMaxRepeat, kBfpMaxWrap / kb));
      for (int b = 0; b < bands; ++b)
        for (int g0 = 0; g0 < groups; g0 += ng_max)
          jobs.push_back({std::min(ng_max, groups - g0), 1});
    } else {
      for (int g = 0; g < groups; ++g)
        jobs.push_back({1, bands});
    }
    const std::size_t a_words =
        std::size_t(bands) * 4 * std::size_t(kc) * strip;
    if (a_words * 4 > kBfpABytes)
      throw std::invalid_argument("BfpGemm: one block exceeds the staging buffers");
    bool staged = false;
    for (const Job& j : jobs) {
      const std::size_t words =
          std::size_t(j.ng * j.nb) * 8 * std::size_t(band) * 64;
      if (words * 4 > kBfpCBytes)
        throw std::invalid_argument("BfpGemm: one job exceeds the staging buffers");
      const bool fits = (staged ? a_end : a_end + a_words) * 4 <= kBfpABytes &&
                        (c_end + words) * 4 <= kBfpCBytes;
      if (!fits) {
        if (jobs_here > 0)
          close();
        staged = false;
      }
      if (!staged) {
        a_end += a_words;
        staged = true;
      }
      c_end += words;
      ++jobs_here;
      ++rc.jobs;
      rc.tiles += j.ng * j.nb * 8;
      rc.weight_bytes += std::size_t(j.ng) * 8 * std::size_t(kb) *
                         kBfpTileWords * 4 * std::size_t(j.nb);
    }
  }
  close();
  return rc;
}

// BfpGemm::Impl::Choose (bfpgemm_s is installed with gufo 0.41.0).
int BfpBand(int max_rows, BfpModeState* state) {
  if (max_rows > kBfpSmallRows) {
    state->streak = 0;
    state->small = false;
  } else if (state->small || ++state->streak >= kBfpSmallStreak) {
    state->small = true;
  }
  return state->small ? 128 : 512;
}

std::vector<Product> LayerProducts(const Config& cfg) {
  const int qw = cfg.heads * cfg.head_dim, kw = cfg.kv_heads * cfg.head_dim;
  return {{"qkv", qw + 2 * kw, cfg.hidden},
          {"o", cfg.hidden, qw},
          {"gate_up", 2 * cfg.inter, cfg.hidden},
          {"down", cfg.hidden, cfg.inter}};
}

int UploadedK(NpuFormat f, int k) {
  const int kp = (k + 31) / 32 * 32;
  switch (f) {
    case NpuFormat::kQ8x2:
      return 2 * kp;
    case NpuFormat::kQ8x1:
      return kp;
    case NpuFormat::kBfp16:
      return k;
  }
  return k;
}

std::size_t ModelArenaBytes(const Config& cfg, NpuFormat f) {
  std::size_t total = 0;
  for (const Product& p : LayerProducts(cfg)) {
    const std::size_t one = f == NpuFormat::kBfp16
                                ? BfpArenaBytes(p.n, p.k)
                                : Q8ArenaBytes(p.n, UploadedK(f, p.k));
    total += one * std::size_t(cfg.layers);
  }
  return total;
}

ForwardCount Forward(const Config& cfg, NpuFormat f, int rows, int kept,
                     BfpModeState* bfp) {
  ForwardCount fc;
  const auto products = LayerProducts(cfg);
  for (int l = 0; l < cfg.layers; ++l) {
    for (std::size_t i = 0; i < products.size(); ++i) {
      const Product& p = products[i];
      // The last layer runs its qkv product for every row (their K/V), the
      // rest only for the kept rows.
      const int r = (l == cfg.layers - 1 && i > 0) ? kept : rows;
      if (r <= 0)
        continue;
      RunCount rc;
      int program = 0;
      if (f == NpuFormat::kBfp16) {
        const int band = BfpBand(r, bfp);
        program = band == 512 ? 1 : 2;
        rc = BfpRun(p.n, p.k, r, band);
      } else {
        rc = Q8Run(p.n, UploadedK(f, p.k), r);
      }
      if (bfp->program != program) {
        if (bfp->program >= 0)
          ++fc.program_switches;
        bfp->program = program;
      }
      ++fc.products;
      fc.total.dispatches += rc.dispatches;
      fc.total.jobs += rc.jobs;
      fc.total.weight_bytes += rc.weight_bytes;
      fc.total.a_bytes += rc.a_bytes;
      fc.total.c_bytes += rc.c_bytes;
      fc.total.tiles += rc.tiles;
    }
  }
  return fc;
}

std::size_t DeviceArenaBytes(std::size_t bytes) {
  const std::size_t unit = std::size_t(64) << 20;
  return std::max(unit, (bytes + unit - 1) / unit * unit);
}

Pinned PinnedFor(const Config& cfg, const NpuFormats& formats) {
  Pinned p;
  std::size_t q8 = 0;
  for (NpuFormat f : {NpuFormat::kQ8x2, NpuFormat::kQ8x1})
    if (formats.Uses(f))
      q8 += ModelArenaBytes(cfg, f);
  if (q8 > 0) {
    p.q8_arena = DeviceArenaBytes(q8);
    p.q8_staging = kQ8ABytes + kQ8CBytes;
  }
  if (formats.Uses(NpuFormat::kBfp16)) {
    p.bfp_arena = DeviceArenaBytes(ModelArenaBytes(cfg, NpuFormat::kBfp16));
    p.bfp_staging = std::size_t(kBfpLanes) * (kBfpABytes + kBfpCBytes);
    p.bfp_instructions = std::size_t(kBfpLanes) * 2 * kBfpLaneWords * 4;
  }
  return p;
}

std::size_t KvBytesPerPosition(const Config& cfg) {
  return std::size_t(cfg.layers) * 2 * std::size_t(cfg.kv_heads) *
         std::size_t(cfg.head_dim) * sizeof(float);
}

}  // namespace gufo::models::qwen3_guard::backbone::npu::plan
