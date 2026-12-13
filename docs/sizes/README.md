# Sized models (4B, 8B, SafeRL): where things are

The larger Qwen3Guard models and Qwen3-4B-SafeRL were added in work packages
that each owned a set of files; this directory keeps their notes.

| Part | Files | State and evidence |
|---|---|---|
| Sharded weights, size table, probes | `src/backbone/weight_set.*`, `src/backbone/config.*`, `src/probe.*` | cpu-tested: `sized_weights`, `sized_probe` |
| Sized GPU engine | `src/backbone/hipx/` | measured on gfx1151 (2026-12-13): loads every size, E3 exactness passes ([../QUALITY.md](../QUALITY.md) "Results on the GPU (measured, gfx1151, 2026-12-13)"); planner cpu-tested (`hipx_plan`) |
| References | `tools/reference/`, `tests/fixtures/sizes/` | reference-captured ([../QUALITY.md](../QUALITY.md) "Sized models") |
| Gen-4B/8B | `src/gen/`, `tests/sized_gen_parity_test.cpp`, `tests/hipx_gen_test.cpp` | measured on the GPU on all 48 (4B: gates unchanged; 8B: G3 under the 0.6B GPU gate); 4B cpu-tested on 12 |
| Stream-4B/8B (`qwen3guard-stream-gpu`) | `src/stream/gpu_provider.*`, `tests/sized_stream_parity_test.cpp`, `tests/hipx_stream_test.cpp` | measured on the GPU on all 20 (S3 under gate 4: 0.0088 / 0.0169); 4B cpu-tested on 6 |
| SafeRL-4B (`qwen3-saferl`) | `src/chat/`, `tests/saferl_*`, `tests/hipx_saferl_test.cpp`; [SAFERL-NOTES.md](SAFERL-NOTES.md) | measured on the GPU (top-1 12/12, identical 11/12, 13.9 tokens/s); cpu-tested (12 renderings, 4 decodes) |
| Hardware kit | `tools/hw/`, `tools/eval/sized_smoke.py`, [../RECIPES.md](../RECIPES.md) | written; paths checked without a GPU |

Status per model: [../STATUS.md](../STATUS.md) "Sized models". GPU steps and
gates: [../HARDWARE.md](../HARDWARE.md) "Sized models on the GPU".
