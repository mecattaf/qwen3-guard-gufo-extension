// Plan arithmetic of the npu backend (src/backbone/npu/plan.hpp) for
// Qwen3-0.6B, host only (no NPU, no XRT):
//   - the four products per layer, checked against the checkpoint's config
//     and safetensors header when GUFO_QWEN3_GUARD_STREAM_MODEL names the
//     model directory (the built-in Qwen3-0.6B shape otherwise);
//   - Q8Gemm parts and slices of every product in one and two planes, and
//     hand-derived values for two of them;
//   - arena bytes per format against the 4 GiB Q8Gemm and 2 GiB BfpGemm
//     limits;
//   - dispatches per Stream push (forwards of 1 to 16 rows) and per user turn
//     (bands of 512 and 128 rows), program switches between the formats;
//   - K/V bytes per stream at the default limits and the pinned host memory
//     of each format choice;
//   - the headline numbers the docs quote (arena bytes, jobs and dispatches
//     per push and per user turn, pinned bytes), asserted exactly.
// --out PATH writes the numbers as JSON (docs/QUALITY.md quotes them).
// Test code only: it reads that environment variable.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <string>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/npu/gemm.hpp"
#include "src/backbone/npu/plan.hpp"
#include "src/backbone/tensor_file.hpp"

namespace bb = gufo::models::qwen3_guard::backbone;
namespace npu = gufo::models::qwen3_guard::backbone::npu;
namespace plan = gufo::models::qwen3_guard::backbone::npu::plan;
namespace json = gufo::json;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

constexpr double kMiB = 1024.0 * 1024.0;
constexpr std::size_t kGiB = std::size_t(1) << 30;

bb::Config Qwen3_0_6B() {
  bb::Config c;
  c.layers = 28;
  c.hidden = 1024;
  c.heads = 16;
  c.kv_heads = 8;
  c.head_dim = 128;
  c.inter = 3072;
  c.vocab = 151936;
  c.max_positions = 40960;
  return c;
}

const npu::NpuFormat kFormats[] = {npu::NpuFormat::kQ8x2, npu::NpuFormat::kQ8x1,
                                   npu::NpuFormat::kBfp16};

struct Choice {
  const char* name;
  npu::NpuFormats formats;
};
const Choice kChoices[] = {
    {"q8x2", {npu::NpuFormat::kQ8x2, npu::NpuFormat::kQ8x2}},
    {"q8x1", {npu::NpuFormat::kQ8x1, npu::NpuFormat::kQ8x1}},
    {"bfp16-prefill", {npu::NpuFormat::kQ8x2, npu::NpuFormat::kBfp16}},
    {"bfp16", {npu::NpuFormat::kBfp16, npu::NpuFormat::kBfp16}},
};

json::Value CountJson(const plan::ForwardCount& f) {
  json::Value o = json::Value::object();
  o["products"] = f.products;
  o["dispatches"] = f.total.dispatches;
  o["jobs"] = f.total.jobs;
  o["weight_bytes_streamed"] = static_cast<long long>(f.total.weight_bytes);
  o["a_bytes"] = static_cast<long long>(f.total.a_bytes);
  o["c_bytes"] = static_cast<long long>(f.total.c_bytes);
  o["program_switches"] = f.program_switches;
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_path;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc)
      out_path = argv[++i];
  json::Value rep = json::Value::object();
  rep["schema"] = "qwen3_guard.npu-plan.v1";

  bb::Config cfg = Qwen3_0_6B();
  const char* dir = std::getenv("GUFO_QWEN3_GUARD_STREAM_MODEL");
  if (dir != nullptr && *dir != '\0') {
    std::string err;
    bb::Config read;
    const bool ok = bb::ReadConfig(dir, &read, &err);
    Expect(ok && bb::IsQwen3_0_6B(read),
           "the checkpoint's config is the Qwen3-0.6B body" + (ok ? "" : ": " + err));
    if (ok)
      cfg = read;
    auto tf = bb::TensorFile::Open(std::string(dir) + "/model.safetensors", &err);
    Expect(tf != nullptr, "the safetensors header parses" + (tf ? "" : ": " + err));
    if (tf) {
      using U = std::uint64_t;
      const U H = U(cfg.hidden), I = U(cfg.inter), QW = U(cfg.heads * cfg.head_dim),
              KW = U(cfg.kv_heads * cfg.head_dim);
      bool shapes = true;
      for (int l = 0; l < cfg.layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        shapes = shapes && tf->Shape(p + "self_attn.q_proj.weight") == std::vector<U>{QW, H} &&
                 tf->Shape(p + "self_attn.k_proj.weight") == std::vector<U>{KW, H} &&
                 tf->Shape(p + "self_attn.v_proj.weight") == std::vector<U>{KW, H} &&
                 tf->Shape(p + "self_attn.o_proj.weight") == std::vector<U>{H, QW} &&
                 tf->Shape(p + "mlp.gate_proj.weight") == std::vector<U>{I, H} &&
                 tf->Shape(p + "mlp.up_proj.weight") == std::vector<U>{I, H} &&
                 tf->Shape(p + "mlp.down_proj.weight") == std::vector<U>{H, I};
      }
      Expect(shapes, "every layer's seven matrices have the shapes the four "
                     "products stack");
      rep["checkpoint"] = std::string(dir);
    }
  } else {
    std::printf("      GUFO_QWEN3_GUARD_STREAM_MODEL is not set: the built-in "
                "Qwen3-0.6B shape\n");
  }

  // ---- products and Q8 parts -----------------------------------------------
  const auto products = plan::LayerProducts(cfg);
  Expect(products.size() == 4 && products[0].n == 4096 && products[0].k == 1024 &&
             products[1].n == 1024 && products[1].k == 2048 &&
             products[2].n == 6144 && products[2].k == 1024 &&
             products[3].n == 1024 && products[3].k == 3072,
         "four products per layer: qkv 4096x1024, o 1024x2048, gate_up "
         "6144x1024, down 1024x3072");
  json::Value pj = json::Value::array();
  std::printf("      product   format  upload k  parts slices kc nt count  arena MiB\n");
  bool parts_ok = true;
  for (const auto& p : products) {
    for (const npu::NpuFormat f : kFormats) {
      json::Value o = json::Value::object();
      o["product"] = p.name;
      o["format"] = std::string(npu::FormatName(f));
      o["n"] = p.n;
      o["k"] = p.k;
      if (f == npu::NpuFormat::kBfp16) {
        const std::size_t b = plan::BfpArenaBytes(p.n, p.k);
        o["arena_bytes"] = static_cast<long long>(b);
        // 9 bytes per 8 values (exponent + 8 mantissas), k padded to 512.
        parts_ok = parts_ok && b == std::size_t(p.n) * ((p.k + 511) / 512 * 512) / 8 * 9;
        std::printf("      %-9s %-6s  %8d  %5s %6s %2s %2s %5s  %9.2f\n", p.name.c_str(),
                    "bfp16", p.k, "-", "-", "-", "-", "-", double(b) / kMiB);
        pj.push_back(std::move(o));
        continue;
      }
      const int k = plan::UploadedK(f, p.k);
      const auto parts = plan::Q8Parts(p.n, k);
      int width = 0, slices = 0;
      for (const auto& q : parts) {
        for (int s = 0; s < q.kp; ++s)
          width += q.SliceCols(s);
        slices += q.kp;
        parts_ok = parts_ok && q.Span() * q.count >= p.n && q.count <= plan::kQ8MaxParts &&
                   q.kc <= plan::kQ8MaxChunks && q.Bytes() >= std::size_t(p.n) * q.k;
      }
      parts_ok = parts_ok && width == k;
      const std::size_t b = plan::Q8ArenaBytes(p.n, k);
      o["upload_k"] = k;
      o["parts"] = static_cast<long long>(parts.size());
      o["slices"] = slices;
      o["kc"] = parts[0].kc;
      o["nt"] = parts[0].nt;
      o["count"] = parts[0].count;
      o["arena_bytes"] = static_cast<long long>(b);
      std::printf("      %-9s %-6s  %8d  %5zu %6d %2d %2d %5d  %9.2f\n", p.name.c_str(),
                  std::string(npu::FormatName(f)).c_str(), k, parts.size(), slices,
                  parts[0].kc, parts[0].nt, parts[0].count, double(b) / kMiB);
      pj.push_back(std::move(o));
    }
  }
  rep["products"] = std::move(pj);
  Expect(parts_ok, "Q8 parts cover every output and input column; bfp16 arenas "
                   "are 9 bytes per 8 values");
  {
    // By hand from q8_gemm.cpp Upload: qkv one plane, k = 1024 -> 2 chunks of
    // 512, one slice (kc 2), 16 stream sets, tiles of 2 x 16 x 8 = 256
    // outputs -> 16 tiles in one part (nt 16): 16 streams x 1 part x
    // (2 x 2 x 16) records x 4352 bytes.
    const auto q = plan::Q8Parts(4096, 1024);
    Expect(q.size() == 1 && q[0].kp == 1 && q[0].kc == 2 && q[0].nt == 16 &&
               q[0].count == 1 && q[0].Bytes() == std::size_t(16) * 64 * 4352,
           "qkv q8x1: one slice of 2 chunks, 16 tiles, 4,456,448 bytes");
    // down two planes, k = 2 x 3072 = 6144 -> 12 chunks -> 4 slices of 3
    // chunks, 4 sets each, tiles of 64 outputs -> 16 tiles (nt 16).
    const auto d = plan::Q8Parts(1024, 6144);
    Expect(d.size() == 1 && d[0].kp == 4 && d[0].kc == 3 && d[0].nt == 16 &&
               d[0].count == 1 && d[0].Bytes() == std::size_t(16) * 96 * 4352,
           "down q8x2: 4 slices of 3 chunks, 16 tiles, 6,684,672 bytes");
  }

  // ---- arenas ------------------------------------------------------------------
  json::Value aj = json::Value::object();
  const std::size_t a_q8x2 = plan::ModelArenaBytes(cfg, npu::NpuFormat::kQ8x2);
  const std::size_t a_q8x1 = plan::ModelArenaBytes(cfg, npu::NpuFormat::kQ8x1);
  const std::size_t a_bfp = plan::ModelArenaBytes(cfg, npu::NpuFormat::kBfp16);
  aj["q8x2"] = static_cast<long long>(a_q8x2);
  aj["q8x1"] = static_cast<long long>(a_q8x1);
  aj["bfp16"] = static_cast<long long>(a_bfp);
  rep["arena_bytes"] = std::move(aj);
  std::printf("      arenas (28 layers): q8x2 %.1f MiB, q8x1 %.1f MiB, bfp16 %.1f MiB\n",
              double(a_q8x2) / kMiB, double(a_q8x1) / kMiB, double(a_bfp) / kMiB);
  Expect(a_q8x2 <= plan::kQ8MaxArenaBytes && a_q8x1 <= plan::kQ8MaxArenaBytes,
         "both Q8 copies fit Q8Gemm's 4 GiB arena");
  Expect(a_q8x2 + a_q8x1 <= plan::kQ8MaxArenaBytes,
         "even one- and two-plane copies together fit one Q8Gemm arena");
  Expect(a_bfp <= plan::kBfpMaxArenaBytes, "the bfp16 copy fits BfpGemm's 2 GiB arena");
  Expect(a_q8x2 > 2 * a_q8x1 - a_q8x1 / 8 && a_q8x2 < 2 * a_q8x1 + a_q8x1 / 8,
         "two planes take about twice one plane");
  // The headline numbers docs/DESIGN.md "NPU plan" quotes, exactly, so a
  // change to plan.cpp's restatement of gufo's layout rules shows here.
  Expect(a_q8x2 == 935854080 && a_q8x1 == 467927040 && a_bfp == 495452160,
         "arenas: q8x2 935,854,080 B (892.5 MiB), q8x1 467,927,040 B (446.25 MiB), "
         "bfp16 495,452,160 B (472.5 MiB)");

  // ---- dispatches ----------------------------------------------------------------
  // A push: forwards of 1..16 rows, every row kept (all reply rows are
  // scored). A user turn: one forward of all its rows, the last row kept
  // (the query verdict) plus the reply template rows the session scores.
  json::Value dj = json::Value::object();
  json::Value pushes = json::Value::array();
  std::printf("      push rows  format  dispatches jobs  weights MiB  A KiB  C KiB\n");
  bool push_ok = true;
  for (const int rows : {1, 2, 4, 8, 9, 16}) {
    for (const npu::NpuFormat f : kFormats) {
      plan::BfpModeState st;
      st.program = f == npu::NpuFormat::kBfp16 ? 1 : 0;
      const auto fc = plan::Forward(cfg, f, rows, rows, &st);
      json::Value o = CountJson(fc);
      o["rows"] = rows;
      o["format"] = std::string(npu::FormatName(f));
      std::printf("      %9d  %-6s  %10d %4d  %11.1f  %5.0f  %5.0f\n", rows,
                  std::string(npu::FormatName(f)).c_str(), fc.total.dispatches,
                  fc.total.jobs, double(fc.total.weight_bytes) / kMiB,
                  double(fc.total.a_bytes) / 1024.0, double(fc.total.c_bytes) / 1024.0);
      if (f != npu::NpuFormat::kBfp16)
        push_ok = push_ok && fc.total.dispatches == 4 * cfg.layers;
      pushes.push_back(std::move(o));
    }
  }
  dj["push"] = std::move(pushes);
  Expect(push_ok, "a push of up to 16 rows is one Q8Gemm dispatch per product "
                  "(112 per forward)");
  {
    // 9..16 rows: two jobs of 8 rows per product (G = 1), so the weights are
    // streamed twice; 1..8 rows stream them once.
    plan::BfpModeState st;
    const auto f8 = plan::Forward(cfg, npu::NpuFormat::kQ8x2, 8, 8, &st);
    const auto f16 = plan::Forward(cfg, npu::NpuFormat::kQ8x2, 16, 16, &st);
    Expect(f16.total.weight_bytes == 2 * f8.total.weight_bytes &&
               f8.total.weight_bytes == a_q8x2,
           "q8x2: 1-8 rows stream the 28-layer arena once, 9-16 rows twice");
    Expect(f8.total.jobs == 112 && f16.total.jobs == 224,
           "q8x2: 112 jobs for 1-8 rows, 224 for 9-16 (8 rows per job)");
    const auto q9 = plan::Forward(cfg, npu::NpuFormat::kQ8x1, 9, 9, &st);
    Expect(q9.total.dispatches == 112 && q9.total.jobs == 168 &&
               q9.total.weight_bytes == 623902720,
           "q8x1, 9 rows: 112 dispatches, 168 jobs, 623,902,720 B streamed");
  }

  json::Value users = json::Value::array();
  std::printf("      user rows  format  band  dispatches jobs  tiles  switches\n");
  // Expected dispatches (and q8x2 jobs) of a user turn, as DESIGN.md and
  // HARDWARE.md quote them: rows, q8x2 dispatches, q8x2 jobs, q8x1, bfp16.
  struct UserWant {
    int rows, q8x2, q8x2_jobs, q8x1, bfp16;
  };
  const UserWant kUserWant[] = {{17, 112, 330, 112, 112},   {64, 112, 875, 112, 112},
                                {128, 112, 1747, 112, 112}, {256, 139, 3491, 112, 112},
                                {512, 220, 6979, 166, 112}, {1024, 410, 13955, 302, 112}};
  bool user_ok = true;
  for (const int rows : {17, 64, 128, 256, 512, 1024}) {
    for (const npu::NpuFormat f : kFormats) {
      plan::BfpModeState st;
      st.program = 0;  // the device last ran pushes (q8gemm)
      const auto fc = plan::Forward(cfg, f, rows, 1, &st);
      for (const UserWant& w : kUserWant) {
        if (w.rows != rows)
          continue;
        if (f == npu::NpuFormat::kQ8x2)
          user_ok = user_ok && fc.total.dispatches == w.q8x2 && fc.total.jobs == w.q8x2_jobs;
        else if (f == npu::NpuFormat::kQ8x1)
          user_ok = user_ok && fc.total.dispatches == w.q8x1;
        else
          user_ok = user_ok && fc.total.dispatches == w.bfp16;
      }
      json::Value o = CountJson(fc);
      o["rows"] = rows;
      o["format"] = std::string(npu::FormatName(f));
      o["tiles"] = fc.total.tiles;
      std::printf("      %9d  %-6s  %4s  %10d %4d  %5d  %8d\n", rows,
                  std::string(npu::FormatName(f)).c_str(),
                  f == npu::NpuFormat::kBfp16 ? (rows > 128 ? "512" : "mix") : "-",
                  fc.total.dispatches, fc.total.jobs, fc.total.tiles, fc.program_switches);
      users.push_back(std::move(o));
    }
  }
  dj["user_turn"] = std::move(users);
  Expect(user_ok, "user turns of 17 to 1024 rows: q8x2 112/112/112/139/220/410 "
                  "dispatches (13,955 jobs at 1024), q8x1 112/112/112/112/166/302, "
                  "bfp16 112 throughout");
  {
    // bfpgemm takes 512-row bands; above 128 rows bfpgemm_s is never chosen.
    const auto r = plan::BfpRun(4096, 1024, 1024, 512);
    Expect(r.dispatches == 1 && r.tiles == 2 * 4 * 8,
           "qkv bfp16, 1024 rows: one dispatch of 2 bands x 4 groups x 8 tiles");
    plan::BfpModeState st;
    int bands[6];
    for (int i = 0; i < 6; ++i)
      bands[i] = plan::BfpBand(16, &st);
    const int after = plan::BfpBand(200, &st);
    Expect(bands[0] == 512 && bands[2] == 512 && bands[3] == 128 && bands[5] == 128 &&
               after == 512,
           "BfpGemm takes bfpgemm_s from the 4th consecutive run of <= 128 rows "
           "and leaves it at the first larger one");
  }
  {
    // bfp16 user turns with q8x2 pushes (the "bfp16-prefill" choice, not
    // the default; the default is q8x2 everywhere and never switches): one
    // switch into q8gemm at the first push, one back at the next turn.
    plan::BfpModeState st;
    const auto u = plan::Forward(cfg, npu::NpuFormat::kBfp16, 300, 1, &st);
    const auto p1 = plan::Forward(cfg, npu::NpuFormat::kQ8x2, 4, 4, &st);
    const auto p2 = plan::Forward(cfg, npu::NpuFormat::kQ8x2, 4, 4, &st);
    const auto u2 = plan::Forward(cfg, npu::NpuFormat::kBfp16, 300, 1, &st);
    Expect(p1.program_switches == 1 && p2.program_switches == 0 &&
               u2.program_switches == 1,
           "bfp16 turns and q8x2 pushes: one program switch at each change of "
           "format, none between pushes");
    dj["switches_turn_then_pushes"] = u.program_switches + p1.program_switches +
                                      p2.program_switches + u2.program_switches;
  }
  rep["dispatches"] = std::move(dj);

  // ---- K/V and pinned memory ---------------------------------------------------
  const std::size_t kv_pos = plan::KvBytesPerPosition(cfg);
  const std::size_t positions = 1024 + 2048;  // default user + reply tokens
  const std::size_t kv_stream = kv_pos * positions;
  const std::size_t kv_budget = kv_stream * 5;  // default: sessions (4) + 1
  Expect(kv_pos == 229376, "K/V per position: 28 x 2 x 8 x 128 x 4 bytes = 229,376");
  std::printf("      K/V: %zu B/position, %.1f MiB per stream at 3072 positions, "
              "%.1f MiB default budget (5 streams)\n",
              kv_pos, double(kv_stream) / kMiB, double(kv_budget) / kMiB);
  json::Value kj = json::Value::object();
  kj["bytes_per_position"] = static_cast<long long>(kv_pos);
  kj["positions_per_stream"] = static_cast<long long>(positions);
  kj["bytes_per_stream"] = static_cast<long long>(kv_stream);
  kj["default_budget_bytes"] = static_cast<long long>(kv_budget);
  rep["kv"] = std::move(kj);

  json::Value mj = json::Value::array();
  std::printf("      formats        q8 arena  bfp arena  staging+ins  pinned MiB\n");
  bool pinned_ok = true;
  for (const auto& c : kChoices) {
    const plan::Pinned p = plan::PinnedFor(cfg, c.formats);
    json::Value o = json::Value::object();
    o["choice"] = c.name;
    o["formats"] = c.formats.Name();
    o["q8_arena"] = static_cast<long long>(p.q8_arena);
    o["q8_staging"] = static_cast<long long>(p.q8_staging);
    o["bfp_arena"] = static_cast<long long>(p.bfp_arena);
    o["bfp_staging"] = static_cast<long long>(p.bfp_staging);
    o["bfp_instructions"] = static_cast<long long>(p.bfp_instructions);
    o["total"] = static_cast<long long>(p.Total());
    std::printf("      %-13s %9.0f  %9.0f  %11.0f  %10.0f\n", c.name,
                double(p.q8_arena) / kMiB, double(p.bfp_arena) / kMiB,
                double(p.q8_staging + p.bfp_staging + p.bfp_instructions) / kMiB,
                double(p.Total()) / kMiB);
    pinned_ok = pinned_ok && p.q8_arena <= plan::kQ8MaxArenaBytes &&
                p.bfp_arena <= plan::kBfpMaxArenaBytes && p.Total() < 4 * kGiB;
    mj.push_back(std::move(o));
  }
  rep["pinned"] = std::move(mj);
  Expect(pinned_ok, "every format choice opens arenas within the limits and pins "
                    "under 4 GiB of host memory");
  {
    const plan::Pinned d = plan::PinnedFor(cfg, npu::NpuFormats{});
    const plan::Pinned q1 = plan::PinnedFor(cfg, kChoices[1].formats);
    const plan::Pinned bp = plan::PinnedFor(cfg, kChoices[2].formats);
    const plan::Pinned bf = plan::PinnedFor(cfg, kChoices[3].formats);
    Expect(d.Total() == 973078528 && q1.Total() == 503316480 &&
               bp.Total() == 2327838720ULL && bf.Total() == 1354760192,
           "pinned: default (q8x2) 973,078,528 B (928 MiB), q8x1 480 MiB, bfp16 user "
           "turns with q8x2 pushes 2220 MiB, bfp16 1292 MiB");
  }

  if (!out_path.empty())
    std::ofstream(out_path) << rep.dump() << "\n";
  std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
