# Sized models (4B, 8B, SafeRL): where things are

The larger Qwen3Guard models and Qwen3-4B-SafeRL were added in work packages
that each owned a set of files; this directory keeps their notes.

| Part | Files | State and evidence |
|---|---|---|
| Sharded weights, size table, probes | `src/backbone/weight_set.*`, `src/backbone/config.*`, `src/probe.*` | cpu-tested: `sized_weights`, `sized_probe` |
| Sized GPU engine | `src/backbone/hipx/` | compiled; planner cpu-tested (`hipx_plan`); not run on a GPU ([../DESIGN.md](../DESIGN.md) "Sized GPU backend") |
| References | `tools/reference/`, `tests/fixtures/sizes/` | reference-captured ([../QUALITY.md](../QUALITY.md) "Sized models") |
| Gen-4B/8B | `src/gen/`, `tests/sized_gen_parity_test.cpp`, `tests/hipx_gen_test.cpp` | 4B cpu-tested on 12 conversations; GPU not run |
| Stream-4B/8B (`qwen3guard-stream-gpu`) | `src/stream/gpu_provider.*`, `tests/sized_stream_parity_test.cpp`, `tests/hipx_stream_test.cpp` | 4B cpu-tested on 6 conversations; GPU not run |
| SafeRL-4B (`qwen3-saferl`) | `src/chat/`, `tests/saferl_*`, `tests/hipx_saferl_test.cpp`; [SAFERL-NOTES.md](SAFERL-NOTES.md) | cpu-tested (12 renderings, 4 decodes); GPU not run |
| Hardware kit | `tools/hw/`, `tools/eval/sized_smoke.py`, [../RECIPES.md](../RECIPES.md) | written; paths checked without a GPU |

Status per model: [../STATUS.md](../STATUS.md) "Sized models". GPU steps and
gates: [../HARDWARE.md](../HARDWARE.md) "Sized models on the GPU".
