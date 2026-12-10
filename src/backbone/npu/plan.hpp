// Host-only plan arithmetic of the NPU backend (no NPU, no XRT, no gufo
// symbols): how gufo's Q8Gemm and BfpGemm lay out and dispatch the
// backbone's products, so the arena sizes, dispatch counts, K/V bytes and
// pinned memory can be computed and tested on any machine
// (tests/npu_plan_test.cpp).
//
// The layouts and planners repeat the arithmetic of gufo
// src/platform/npu/q8_gemm.cpp (Upload's parts, Impl::Plan) and
// src/platform/npu/bfp_gemm.cpp (Shape, Words, Impl::Plan for one call,
// Impl::Choose, Open's staging lanes) at 06aea4c2 (v0.41.0, MIT, Copyright
// (c) 2026 gufo contributors): the constants are the same, the loops are
// restated to count instead of pack. EmulatedGemm slices its Q8 rows with
// Q8Parts, so the emulation and the plan share one reading.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/npu/gemm.hpp"

namespace gufo::models::qwen3_guard::backbone::npu::plan {

// ---- Q8Gemm (q8_gemm.cpp) ------------------------------------------------
inline constexpr int kQ8Streams = 16, kQ8Rec = 4352, kQ8Codes = 4096;
inline constexpr int kQ8MaxA = 8, kQ8MaxTiles = 32, kQ8MaxParts = 64,
                     kQ8MaxChunks = 4, kQ8MaxPartTiles = kQ8MaxTiles / 2;
inline constexpr std::size_t kQ8RecWords = kQ8Rec / 4, kQ8OutWords = 128;
inline constexpr std::size_t kQ8ABytes = std::size_t(16) << 20,
                             kQ8CBytes = std::size_t(16) << 20;
inline constexpr std::size_t kQ8MaxArenaBytes = std::size_t(4) << 30;

// One group of at most 32768 codes of a matrix row (Q8Gemm's Part).
struct Q8Part {
  int k0{0}, k{0};
  int kp{1};     // K slices (stream sets)
  int kc{1};     // chunks of 512 codes per slice
  int nt{1};     // tiles of 8 outputs per core
  int count{1};  // output parts
  [[nodiscard]] int Sets() const { return kQ8Streams / kp; }
  [[nodiscard]] int Span() const { return 2 * Sets() * nt * 8; }
  [[nodiscard]] int Records() const { return 2 * kc * nt; }
  [[nodiscard]] std::size_t Bytes() const {
    return std::size_t(kQ8Streams) * std::size_t(count) *
           std::size_t(Records()) * kQ8Rec;
  }
  // Columns of slice s: [k0 + s * kc * 512, + SliceCols(s)).
  [[nodiscard]] int SliceBegin(int s) const { return k0 + s * kc * 512; }
  [[nodiscard]] int SliceCols(int s) const;
};

// The parts of an n x k matrix (k a positive multiple of 32). Throws
// std::invalid_argument where Q8Gemm::Upload throws ("too many outputs").
[[nodiscard]] std::vector<Q8Part> Q8Parts(int n, int k);
// Arena bytes the matrix takes (each part rounded up to 4096 bytes).
[[nodiscard]] std::size_t Q8ArenaBytes(int n, int k);

struct RunCount {
  int dispatches{0};  // program starts (Q8Gemm groups / BfpGemm dispatches)
  int jobs{0};
  std::size_t weight_bytes{0};  // arena bytes the jobs stream
  std::size_t a_bytes{0}, c_bytes{0};  // staged rows and outputs
  int tiles{0};  // BfpGemm output tiles (band x 128-output column)
};
// One Q8Gemm::Run of `rows` rows of the n x k matrix. Throws
// std::invalid_argument where Q8Gemm::Impl::Plan throws.
[[nodiscard]] RunCount Q8Run(int n, int k, int rows);

// ---- BfpGemm (bfp_gemm.cpp) ----------------------------------------------
inline constexpr int kBfpGroup = 1024, kBfpKc = 512, kBfpKb = 64;
inline constexpr int kBfpMaxRepeat = 64, kBfpMaxWrap = 1023;
inline constexpr int kBfpLanes = 6, kBfpSmallRows = 128, kBfpSmallStreak = 4;
inline constexpr std::size_t kBfpTileWords = 2304;
inline constexpr std::size_t kBfpABytes = std::size_t(64) << 20,
                             kBfpCBytes = std::size_t(64) << 20;
inline constexpr std::size_t kBfpLaneWords = std::size_t(1) << 18;
inline constexpr std::size_t kBfpMaxArenaBytes = std::size_t(2) << 30;

// Arena bytes of an n x k matrix (Words(Shape(n, k)) * 4).
[[nodiscard]] std::size_t BfpArenaBytes(int n, int k);
// One BfpGemm::Run of one call of `rows` rows with `band` rows per band (512:
// bfpgemm, 128: bfpgemm_s).
[[nodiscard]] RunCount BfpRun(int n, int k, int rows, int band);
// BfpGemm::Impl::Choose over a sequence of Runs: the band of each Run given
// the streak state; `streak` and `small` carry the state between calls, and
// `program` the program the device ran last (0 q8gemm, 1 bfpgemm, 2
// bfpgemm_s; -1 none), so forwards can count hardware-context switches.
struct BfpModeState {
  int streak{0};
  bool small{false};
  int program{-1};
};
[[nodiscard]] int BfpBand(int max_rows, BfpModeState* state);

// ---- the backbone ----------------------------------------------------------
// One product of a layer: qkv (q, k, v stacked), o, gate_up (stacked), down.
struct Product {
  std::string name;
  int n{0}, k{0};
};
[[nodiscard]] std::vector<Product> LayerProducts(const Config& cfg);

// The matrix shape a format uploads: q8x2 doubles k (rounded to 32).
[[nodiscard]] int UploadedK(NpuFormat f, int k);
// Arena bytes of every product of every layer in `f` (Q8Gemm's for the Q8
// formats, BfpGemm's for bfp16).
[[nodiscard]] std::size_t ModelArenaBytes(const Config& cfg, NpuFormat f);

struct ForwardCount {
  int products{0};
  RunCount total;
  int program_switches{0};  // xclbin changes, the first program included
                            // when it differs from the previous forward's
};
// One backbone forward of `rows` rows in format `f` (all layers; the last
// layer's attention input and MLP run only for `kept` rows, as the backend
// trims them). `bfp` carries BfpGemm's band choice across forwards.
[[nodiscard]] ForwardCount Forward(const Config& cfg, NpuFormat f, int rows,
                                   int kept, BfpModeState* bfp);

// Host memory the NPU programs pin (XRT host_only and cacheable buffers):
// Q8Gemm's staging (A, C) and arena; BfpGemm's six lanes of staging and
// instruction buffers and its arena. Arenas as the device Gemm opens them
// (DeviceArenaBytes).
struct Pinned {
  std::size_t q8_arena{0}, q8_staging{0};
  std::size_t bfp_arena{0}, bfp_staging{0}, bfp_instructions{0};
  [[nodiscard]] std::size_t Total() const {
    return q8_arena + q8_staging + bfp_arena + bfp_staging + bfp_instructions;
  }
};
// The arena a device Gemm opens for `bytes` of matrices: rounded up to 64
// MiB, so a few extra matrices fit.
[[nodiscard]] std::size_t DeviceArenaBytes(std::size_t bytes);
[[nodiscard]] Pinned PinnedFor(const Config& cfg, const NpuFormats& formats);

// Host bytes one position of a sequence's F32 K/V takes (all layers).
[[nodiscard]] std::size_t KvBytesPerPosition(const Config& cfg);

}  // namespace gufo::models::qwen3_guard::backbone::npu::plan
