# Upstream

| What | Upstream | Revision | Files used | How |
|---|---|---|---|---|
| gufo | gufo-org/gufo | 06aea4c2a05a199eb053e10a14ec6ee4b858673f (v0.41.0) | `src/models/qwen3_reranker/{config,engine,probe,prompt}.cpp` | adapted (see file headers) |
| gufo (GPU backend) | gufo-org/gufo | 06aea4c2a05a199eb053e10a14ec6ee4b858673f (v0.41.0) | `src/models/qwen3_reranker/` engine, kernels and attention planner | adapted into `src/backbone/hip/`: device code with few changes, the engine and host planning with more; per file below. Its GEMM is also linked, unchanged, by the sized backend `src/backbone/hipx/` (section "Sized GPU backend") |
| gufo extension API | gufo-org/gufo | 06aea4c2 | `<gufo/ext/...>` public headers (the GPU backend adds `<gufo/ext/safetensors.hpp>` and the `gufo_ext_hip` target); experimental `gufo::qwen_family` tokenizer | linked |
| LFM3 extension | gufo-org/lfm3-gufo-extension | 53d92491ea26dc0af8f79fe2e661fca1925bf634 | `npu/host_ops.hpp` | pattern |
| LFM3 extension (NPU backend) | gufo-org/lfm3-gufo-extension | cd7b8514bfced4d125a32dc990d6e0df71eaa9da (v0.7.0, the registry-reviewed revision; its `npu/` equals 53d92491's) | `npu/` backbone, dense products, engine, runtime | adapted into `src/backbone/npu/`; per file below |
| gufo NPU programs | gufo-org/gufo | 06aea4c2 (v0.41.0) | `<gufo/ext/experimental/npu.hpp>` (`Device`, `Q8Gemm`, `BfpGemm`, `ProbeDevices`, `FindDesign`, `host::EncodeBfp16Blocks`) and the shipped `q8gemm`/`bfpgemm` designs | linked (the gufo executable exports the symbols); host and kernel arithmetic read for the plan and the emulation, below |
| pplx-decider extension | pplx-decider-gufo-extension | e03b0ad1a4778c3ad208364e9a359c723f016073 | `src/provider.cpp`, `src/runner.cpp` | pattern |
| Qwen3Guard-Gen-0.6B | Qwen/Qwen3Guard-Gen-0.6B | fada3b2f655b89601929198343c94cd2f64d93cc | `tokenizer_config.json` chat template | copied text (`tools/reference/extract_template.py`) |
| Qwen3Guard-Stream-0.6B | Qwen/Qwen3Guard-Stream-0.6B | 74e1479150e9029d6778993f00491108323bb6f8 | `config.json` head sizes and label maps; `modeling_qwen3_guard.py` (heads, `stream_moderate_from_ids`) and `configuration_qwen3.py` | heads and token stream reimplemented in C++ from the reading; the two Python files run only in `tools/reference/stream_reference.py`, after their SHA-256 is checked (below) |
| nemotron_asr extension | registry `nemotron_asr` (staged copy) | as staged | `model.hpp`, `runner.cpp`, the resampler split test | pattern: the stream open/push/finish lifecycle and the split-invariance test idea; no code copied |
| transformers (Stream reference) | huggingface/transformers | 4.57.1 (torch 2.9.1) | runs the checkpoint's modelling code for the Stream reference (it does not construct under 5.17) | reference implementation for the Stream parity test |
| transformers | huggingface/transformers | 5.17.0 | Qwen3 modelling code | reference implementation for the parity tests |

## GPU backend: files from gufo's qwen3_reranker at 06aea4c2

Donor: `src/models/qwen3_reranker/` of gufo-org/gufo at
`06aea4c2a05a199eb053e10a14ec6ee4b858673f` (v0.41.0), MIT, Copyright (c) 2026
gufo contributors. Same body as Qwen3Guard-Gen-0.6B (Qwen3-0.6B, 28 x 1024,
16/8 heads of 128, intermediate 3072, BF16), kernels for gfx1151. Every
changed file carries a header naming the donor file and its changes. The
only private names the donor used were its own (`src/models/qwen3_reranker/...`
includes and `<gufo/ext/generated/qwen3_reranker_constants.hpp>`); none
remain. Nothing else the GPU backend needs is outside the public
`<gufo/ext/...>` surface.

| Donor file (SHA-256) | Here | Changes |
|---|---|---|
| `hip/rr_gemm.hpp` (`aa239f0d...e03fa2`) | `src/backbone/hip/rr_gemm.hpp` | provenance header; namespace `gufo::models::qwen3_reranker::rr` to `gufo::models::qwen3_guard::backbone::hip::rr`; one include path. No code change. |
| `hip/rr_rope.hpp` (`42413613...ceb722`) | `src/backbone/hip/rr_rope.hpp` | provenance header; namespace (`...::rrc`). No code change. |
| `hip/rr_attn.hpp` (`e3fb5426...4c68cc`) | `src/backbone/hip/rr_attn.hpp` + `rr_plan.hpp` | provenance header; namespace (`...::rra`); include paths; the host half (`Tile`, `kTilesPerBlock`, `SeqSpec`, `Plan`, `BuildPlan`) moved verbatim to the new host-only `rr_plan.hpp`, which it includes. Device code unchanged. |
| `hip/rr_kvprep.hpp` (`51ff82d1...e729ed`) | `src/backbone/hip/rr_kvprep.hpp` + `rr_plan.hpp` | provenance header; namespace; include paths; `RowSlots` and `BuildRowSlots` (host) moved verbatim to `rr_plan.hpp`. Device code unchanged. |
| `hip/kernels.hpp` (`5f315783...1a3e8a`) | `src/backbone/hip/kernels.hpp` + `plan.hpp` | namespace (`...::k`); the shape constants, `kLdR`, `SeqSpec`, `AttnPlan` and the `BuildAttnPlan` declaration moved unchanged to the host-only `plan.hpp` (included); `Head` (final norm plus the yes/no dot products and margin of each pair's last row) replaced by `FinalNorm` (the same norm, writing the fp32 hidden rows) and `HeadRows` (dot products of those rows with any list of output-projection rows). Every other declaration unchanged. |
| `hip/kernels.hip` (`c4e363d9...2c6e9f`) | `src/backbone/hip/kernels.hip` | header; namespace; include paths; `HeadK` split into `FinalNormK` (its norm code unchanged; writes `hidden_out` always) and the new `HeadRowsK` (one block per output id; the same per-thread `fmaf` over 4 elements and fixed-order `BlockSum256` as `HeadK`'s yes/no dots, so a logit has one value whichever path reads it); `BuildAttnPlan` moved unchanged to `plan.cpp`. All GEMM, attention, K/V-prep, embedding and norm kernels unchanged. |
| `engine.hpp` (`115b708f...e463b7`) | `src/backbone/hip/engine.hpp` | namespace; the backbone's `Config` (`src/backbone/config.hpp`) instead of the donor's; `EngineOptions`: `boundary_marker` became `boundary_prefixes` (the two policy preambles; the boundary is the longest one a sequence starts with), `dump_hidden` became `Score(..., want_hidden)`, new `head_ids`, `output_head`, `prefer_stored_lm_head`; `PairScore` (yes, no, margin) became `ScoreOutput` (logits of `head_ids` and hidden rows at the last `keep_last` rows of each sequence); new `Logits()` for host hidden rows over any ids or the whole vocabulary; `HasOutputHead`, `OutputHeadName`, `WeightBytes`. `Status` (with `kDeviceLost`), `max_batch_tokens`, `max_kv_slots`, `last_layer_trim`, `profile`, `shared_prefix` kept. |
| `engine.cpp` (`214c75b0...fc0927`) | `src/backbone/hip/engine.cpp` + `plan.cpp` | Kept: `IsDeviceLoss`, `DeviceError`, the `QRR_HIP` check, `DevBuf`, stream and event handling, the safetensors header reading through `<gufo/ext/safetensors.hpp>`, the upload and 2-D pitched copy, the 28-layer loop with its fused GEMM epilogues, packed attention, the trimmed last layer, the shared prefix and micro-batching, and the status mapping (`kDeviceLost` for device loss, `kFailed` otherwise, `kCancelled` between layers). Changed: the weight list as data (`PlanWeights`: the donor's tensors, stacking and pitches, plus `lm_head.weight` when the config or the option picks it; the Gen checkpoint stores it separately, `tie_word_embeddings` true, so the embedding is read by default as transformers does); the host halves of `Capacity`, `Forward` and `Score` moved to `plan.cpp` (`CountActivations`, `PlanForward`, `PlanMicroBatches`, `SharedPrefixValid`) and called from here; the last layer keeps `keep_last` rows per sequence (`d_last` became `d_keep`), the trimmed plan has one single-query sequence per kept row (the donor's trimmed spec, repeated); the readout is `FinalNorm` + `HeadRows` over `head_ids` (the three label tokens) instead of `Head`; `Create` checks the shape with the backbone's `IsQwen3_0_6B` and the head ids' range. |
| `runner.cpp` (`7c427667...1fc947`) | `src/backbone/hip/hip_backbone.cpp`, `src/gen/runner.cpp` | pattern only: the status-to-error mapping and the lost-device refusal (the donor's `RerankRunner::device_lost`; `DecisionRunner` has no such hook, so the Gen runner refuses by itself). No code copied. |
| `extension.cmake` (`791e9b62...ceee05`) | `extension.cmake` | pattern: a HIP target linking `gufo_ext_hip` and `hip::host` with `gufo_extension_hip_sources(... hip/kernels.hip)`; the GPU test labelled `gpu;hip;gfx1151;...;quality;external-model` with `SKIP_RETURN_CODE 77` and a resource lock. Added here: `HIP_STANDARD 20` (kernels.hpp includes the host planner). |
| `tests/engine_test.cpp` (`8daae34e...2703fb`) | `tests/hip_gen_test.cpp` | pattern: the exactness checks (batched against alone, order, shared against unshared prefix, trim against untrimmed, small budgets, cancellation, invalid input) and accuracy against an FP32 reference. Rewritten for the guard's label logits; no code copied. |
| `docs/internal/models/qwen3-reranker-0.6b/FORWARD.md` (`2dabd9d1...90bc14`), `QUALITY.md` (`912a85e4...89b6c6`), `EXPERIMENTS.md` (`b72c7a48...39bc23`) | `docs/HARDWARE.md`, `docs/QUALITY.md` | read: the layer order and row pitches, canonical tiling, the tolerances (per pair 0.15, mean 0.030, p99 0.10, long inputs 0.10, top-1 unless the gap is below 0.15) used provisionally for the guard's GPU gates. |
| `provider.cpp` (`7dc35457...0af392`) | — | not used: this repository's provider registration already existed (`src/provider.cpp`). |

Not taken: `config.cpp`, `probe.cpp`, `prompt.cpp`, `extension.cpp` (their
wave-1 adaptations already live in `src/backbone/config.cpp`, `src/probe.cpp`
and `src/gen/prompt.cpp`), `tests/bench/`, the goldens. The engine keeps no
K/V between calls, so Gen's category decoding re-runs the sequence per new
token on the GPU (`GenModel` re-prefill path); a K/V decode kernel is a
follow-up to decide from GPU-lane timings (docs/HARDWARE.md).

## Sized GPU backend (`src/backbone/hipx/`): what is reused, what is new

The 4B and 8B models (36 layers, hidden 2560 or 4096, 32/8 heads of 128,
intermediate 9728 or 12288) run on a second GPU backend, the generic-GEMM
engine in `src/backbone/hipx/`. It takes no new file from the donor. It
includes `src/backbone/hip/kernels.hpp` and links the donor's GEMM
(`k::Gemm` -> `rr::Gemm` in `src/backbone/hip/rr_gemm.hpp`, from gufo
`src/models/qwen3_reranker/hip/rr_gemm.hpp` at 06aea4c2, MIT, unchanged).
That GEMM takes BF16 weights and inputs with FP32 accumulation. It is
shape-generic by its own contract: n % 128 == 0, k % 32 == 0, any token count,
batch-invariant. Every matrix of the three shapes meets that contract.
Nothing in `src/backbone/hip/` was edited for it.

| hipx file | From the donor | New here |
|---|---|---|
| `shape.hpp` | the row pitch rule k + 64 for every bf16 GEMM operand (donor FORWARD.md, as in `src/backbone/hip/plan.hpp`) | the runtime `Shape` from config.json; the size-table check; the kernel requirements (head_dim 128; 1, 2, 4 or 8 Q heads per K/V head; GEMM widths) |
| `plan.hpp`, `plan.cpp` (host only) | the weight stacking: q, k, v rows in one matrix, gate then up rows in one matrix, each at pitch k + 64 (the donor's `LoadWeights`, as `PlanWeights` in `src/backbone/hip/plan.cpp`) | sized from the `Shape`; output head choice with no head (Stream) and no upload of a tied model's stored lm_head; RoPE table in the CPU backend's float32 form; packed row layout with any kept positions per sequence; forwards of at most 4096 rows split between sequences; workspace bytes |
| `ops.hpp`, `ops.hip` | `F2Bf`/`Bf2F` and the fixed-order block sum (`BlockSum256`) of `kernels.hip` | every kernel: embedding gather, RMSNorm to bf16, per-head q/k RMSNorm + rotate_half RoPE, causal GQA attention in FP32 (online softmax over 128-key chunks, one block per query row and K/V head), residual add, SiLU x up to bf16, final norm, output-projection rows (64 ids x 16 rows per block, one fmaf chain per logit) |
| `engine.hpp`, `engine.cpp` | `Status` and its device-loss mapping (`IsDeviceLoss`, `DeviceError`, the check macro), the `DevBuf` holder, the pitched 2-D upload of each matrix, cancellation polled between layers, several sequences packed in one forward | the layer as the CPU backend computes it, with `k::Gemm` for the four projections and no fused epilogue, tile planner, shared-prefix run or last-layer trim; weights through `WeightSet` one tensor at a time (shards); any kept positions; head logits for any ids on the device; a gfx1151 check at load |
| `hipx_backbone.hpp`, `hipx_backbone.cpp` | nothing directly: they repeat this extension's `src/backbone/hip/hip_backbone.cpp` (states of token ids, Clone, Truncate, Forward, the status-to-exception mapping, which follows the donor's `runner.cpp`) | `PrefillLast` with any head ids read on the device and the shared prefix recomputed per sequence; `Describe` |

Tests: `tests/hipx_plan_test.cpp` (CPU: shapes, the weight plan against the
real checkpoint headers, the row layout, byte counts). `tests/hipx_equiv_test.cpp`
is a device test on Gen-0.6B: hipx against the 0.6B engine, plus hipx's
exactness checks. Its checks follow the pattern of the donor's
`tests/engine_test.cpp` (batched against alone, order, cancellation, invalid
input). No donor code is copied into the tests.

## NPU backend: files from lfm3 and gufo

`src/backbone/npu/` is the LFM3 extension's NPU backbone (gufo-org/lfm3-gufo-extension
`npu/` at `cd7b8514bfced4d125a32dc990d6e0df71eaa9da`, v0.7.0, MIT,
Copyright (c) 2026 gufo contributors), carried over to the Qwen3 dense layer
of Qwen3Guard-Stream-0.6B. The staged copy at 53d92491 has the same `npu/`
files. Each file here names what it took in its header.

| Donor file (SHA-256) | Here | How |
|---|---|---|
| `npu/README.md` (`bb0d2c4f...43122d`) | `docs/DESIGN.md` "NPU backend" | read: Q8Gemm for up to 16 rows, BfpGemm for longer prompts, host operators, chunked prefill, replay |
| `npu/dense.cpp` (`492b82ba...3ed7f8`), `npu/dense.hpp` (`ba8ce99c...065947`) | `q8_quant.cpp`, `q8_quant.hpp`, `device_gemm.cpp` | `Quantize32` (f16-rounded scale, codes in [-127, 127]) copied; the two-plane treatment (codes and residual, K doubled, the row repeated per plane) adapted from `Dense` for BF16 input; the process-wide NPU opened once and kept, Q8Gemm and BfpGemm behind one product call. Changed: arenas sized from the model instead of a fixed 3 GiB and 2 GiB, only the needed programs opened, BF16 to BfpGemm through `UploadBf16`, no GGUF |
| `npu/backbone.cpp` (`5c9743be...c71c98`), `npu/backbone.hpp` (`aedce577...51be21`) | `npu_backbone.cpp`, `npu_backbone.hpp` | pattern: stacked products per layer, the format chosen by the forward's row count (`kQ8Rows`), prompts in passes of 512 rows (`kChunkRows`). The layer itself is the CPU backend's Qwen3 layer (q/k RMSNorm, no attention gate, no convolutions); no output head |
| `npu/engine.cpp` (`c74fd976...02cf0c`), `npu/engine.hpp` (`dca19791...f48c0e`) | `docs/DESIGN.md` "NPU backend", K/V | read: the shared backbone and the replay of a session's history when it is not resident. Not copied: K/V live per stream in host memory here, so no residency replay is needed; the Stream API's `replay` is the API-level counterpart |
| `npu/runtime.cpp` (`a0b413da...e5b0d3`), `npu/runtime.hpp` (`9fbb1993...f2f384`) | — | read: one sequence's K/V and positions on the NPU path; replaced by `SequenceState` |
| `npu/host_ops.hpp` (`7be56d3d...d8f709`) | `src/backbone/thread_pool.*` | the persistent pool (already used by the CPU backend) |

From gufo at 06aea4c2 (MIT), read for the plan and the emulation, linked
through the public experimental header; no code copied except as noted:

| File (SHA-256) | Used for |
|---|---|
| `src/platform/npu/q8_gemm.cpp` (`bcaeb4ce...4f7f5e`), `q8_gemm.hpp` (`d7581ec5...2b8722`) | `plan.cpp` restates `Upload`'s parts and slices and `Impl::Plan`'s jobs and dispatches; `emulated_gemm.cpp` restates `Upload`'s int16 block scales, `Pack`'s int16 rows and `Unpack`'s float expression |
| `src/platform/npu/bfp_gemm.cpp` (`33df63a4...e68f5a`), `bfp_gemm.hpp` (`f77f9214...dbbbf7`) | `plan.cpp` restates `Shape`, `Words`, `Impl::Plan` and `Impl::Choose` (bands, `bfpgemm_s`) and the lanes; the emulation's padding to 512 inputs |
| `src/platform/npu/host_ops.cpp` (`a75cfbe7...3ed8bc`), `host_ops.hpp` (`e82637d9...5caaca`) | `EncodeBfp16Blocks` called by the emulation (shared code); `RopeNeox`/`RopeNeoxRow` compared in `npu_backbone_test`; `Attention`'s row/tiled switch read (why the CPU backend's attention is used) |
| `src/platform/npu/npu.hpp` (`6115430a...e1a304`) | `Device`, `ProbeDevices`, `FindDesign` |
| `src/platform/npu/kernels/q8gemm/q8gemm.cc` (`0ddf0059...9a62f6`) | the cores' int32 block dots, int64 accumulation, `floor(acc / 2^24)` and `acc mod 2^32` outputs |
| `src/platform/npu/kernels/bfpgemm/bfpgemm.cc` (`12041786...afeb62`), `bfpgemm.py` (`4b09b8e2...f3e4cf`) | the bf16 output tile accumulated per 64-input call (the emulation's assumed part) |
| `src/models/embedding_gemma2/npu/encoder_npu.cpp` (`1cc0b9bc...1981b4`) | BF16 safetensors to BfpGemm (`UploadBf16`) and the `--npu` / `ProbeDevices` pattern |
| `docs/internal/npu.md` (`68a50dca...12bc38`) | dispatch and hardware-context costs (read) |

Model file hashes: [models.lock.json](models.lock.json) (gufo's lock format:
every file `gufo model install` fetches, with size and SHA-256). The Stream
repository's Python files are not installed; the reference script pins them:

| File | Bytes | SHA-256 |
|---|---|---|
| `modeling_qwen3_guard.py` | 29009 | 7bd84a5e3452ae798452f3aed75c6a2e2709f9d89afbfb3cda26b2b390300f43 |
| `configuration_qwen3.py` | 11817 | db0bc8f36ab1857247263250cd37d62a3be8dacb58c75f486ddfbc0510dbb83e |

To refresh the template after a model update: rerun
`tools/reference/extract_template.py`, then `tools/reference/gen_reference.py`
on the new weights, and update the revisions here and in `extension.json`.
For Stream, rerun `tools/reference/stream_reference.py` (pin the new Python
files' hashes in it first) and update `tests/fixtures/stream/MANIFEST.json`.
