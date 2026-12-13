# Sized models (4B, 8B): scaffold notes

Written by package gs-foundation. What exists after P1:

- `src/backbone/weight_set.*`: `WeightSet::Open(dir)` for one `model.safetensors`, an index plus shards, or the
  `model-*-of-*.safetensors` glob. The CPU backbone and the Stream heads load through it.
- `src/backbone/config.*`: `SizeName(cfg)` (`0.6b`, `4b`, `8b`, or empty) and `IsSupportedSize`.
- `BackendFactories::hip_sized` and `hipx::CreateSizedHipBackbone` (a stub: "sized hip backend not built").
- `src/probe.*`: `ProbeGen`/`ResolveGen` (all three sizes), `ProbeStream` (0.6B only), `ProbeStreamGpu`, `ProbeSaferl`.
- Providers `qwen3guard-stream-gpu` and `qwen3-saferl` are declared and register stubs whose runner refuses.
- Every file owned by P2 to P7 exists as a compiling stub and is already listed in `extension.json` and `extension.cmake`;
  test stubs return 77.
