# Design

How the qwen3_guard extension is built, and why. What has actually run is in
[STATUS.md](STATUS.md); what is planned is marked *planned*.

## Packaging

One extension, four decision providers, one shared backbone:

| Provider | Model ids | Probe | State |
|---|---|---|---|
| `qwen3guard-gen` | `qwen3guard-gen-0.6b`, `qwen3guard-gen-4b`, `qwen3guard-gen-8b` | `architectures` has `Qwen3ForCausalLM`, the weights are `model.safetensors` or an index plus shards, the chat template in `tokenizer_config.json` contains `<BEGIN SAFETY POLICY>` and `'Safety: Controversial'`, and the shape is one of the size table's three | 0.6B: measured on the GPU (2026-12-13); 4B: cpu-tested; 8B: compiled, not run |
| `qwen3guard-stream` | `qwen3guard-stream-0.6b` | `architectures` has `Qwen3ForGuardModel`, `config.json` has the five head sizes, and the trunk is the 0.6B shape | on the XDNA NPU (measured on 2026-12-13: device bits equal the CPU emulation of its number formats); the CPU backend is a test reference |
| `qwen3guard-stream-gpu` | `qwen3guard-stream-4b`, `qwen3guard-stream-8b` | as `qwen3guard-stream`, with hidden 2560 or 4096 | 4B: cpu-tested (CPU backend, the trunk the GPU runs); 8B: compiled, not run; nothing run on the GPU |
| `qwen3-saferl` | `qwen3-4b-saferl` | `Qwen3ForCausalLM`, the 4B shape, no Gen template, and a `README.md` that names `Qwen3-4B-SafeRL` (a directory name is never evidence) | cpu-tested (CPU backend), not run on the GPU |

The Gen probe looks at the template text, not the architecture alone, so a
plain Qwen3 chat model or gufo's own Qwen3-Reranker is never taken for the
guard (tests/probe_test.cpp, tests/sized_probe_test.cpp). Resolve requires
one of the three shapes of the size table (`backbone::SizeName`): 0.6B (28
layers, hidden 1024, 16/8 heads of 128, intermediate 3072), 4B (36 layers,
hidden 2560, 32/8 heads of 128, intermediate 9728) or 8B (36 layers, hidden
4096, 32/8 heads of 128, intermediate 12288), all with vocabulary 151936;
any other shape is refused with a message that names it.

Placement: Gen and every 4B or 8B model on the GPU (HIP, gfx1151), Stream-0.6B
on the NPU. The 0.6B shape runs on the fused engine of `src/backbone/hip/`;
every other shape on the generic-GEMM engine of `src/backbone/hipx/` ("Sized
GPU backend" below). The CPU backend is built always and is the oracle for
all of them; no provider serves on it.

## Backbone and backends

`src/backbone/backbone.hpp` is the device boundary:

- `Backend {kCpu, kHip, kNpu}`, chosen by `--guard-backend`. Gen's default
  is `hip` when the build has the hip backend and a gfx1151 GPU is visible,
  else `cpu` (`ChooseGenBackend`); Gen refuses `npu`. Stream's default is
  `cpu`; `--npu` (or `--guard-backend npu`) selects the NPU after
  `gufo::npu::ProbeDevices()` finds one, and Stream refuses `hip`. A backend
  the build or the machine lacks is reported, never replaced silently.
- `SequenceState`: one sequence's KV cache with a fixed capacity.
  `NewState`, `Clone(state, length, capacity)`, `Truncate`.
- `Forward(state, ids, keep, hidden, cancelled)`: appends `ids` at the
  state's current position and writes the final-norm hidden rows listed in
  `keep` (indices into `ids`). Cancellation leaves the state unchanged.
- `Logits(hidden, rows, vocab_subset, out)`: the output head, full or over a
  subset of the vocabulary.
- `PrefillLast(seqs, keep_last, shared_prefix, head_ids, head_logits,
  hidden)`: independent prefills from position 0 that read the last
  `keep_last` rows of each sequence (hidden rows and logits over `head_ids`),
  keeping no state. The default runs `Forward` per sequence; hip packs them
  into one forward and runs a shared prefix once.
- `KeepsKv()`: false for hip and hipx, whose states hold token ids only.
- `DeviceLostError`: thrown when the GPU is gone; the Gen runner then refuses
  every later request (gufo's `DecisionRunner` has no `device_lost` hook in
  API 0.3.76, unlike `RerankRunner`).

Gen uses `Forward` for the prompt and one token at a time for decoding;
Stream uses `Forward` for the user turn and then for up to 16 reply tokens at
a time, keeping every row, with one `SequenceState` per stream.
`SequenceState::bytes()` and `Backbone::StateBytesPerPosition()` let the
session layer budget K/V memory before a state grows; the CPU state grows
geometrically but never past its capacity. The NPU backend follows the LFM3
extension's pattern (Q8Gemm for up to 16 rows; for longer prompts Q8Gemm by
default, BfpGemm as lfm3 does available; host ops for norms, RoPE and
attention): "NPU backend" below.

### HIP backend (written, compiled, not run)

`src/backbone/hip/` is adapted from gufo's in-tree Qwen3-Reranker engine at
06aea4c2 (MIT): the kernels with few changes, the engine with more (the
changes below; [UPSTREAM.md](../UPSTREAM.md) lists them per file):
BF16 weights repacked with row pitch k + 64, batch-invariant WMMA GEMMs
with fused epilogues (qkv + q/k-norm + RoPE, O + residual + norm, gate/up +
SiLU, down + residual), packed varlen attention over 16-query tiles,
canonical tiling at a boundary, a shared prefix run once per micro-batch,
the last layer trimmed to the rows that are read, micro-batches by tokens and
K/V slots, and HIP errors mapped to `kDeviceLost` or `kFailed`. Its kernels
are written for this one shape (Qwen3-0.6B), which Gen-0.6B has.

What changed for the guard:

- Readout: the reranker read one row per pair and dotted it with the "yes"
  and "no" rows of the head. The guard reads `keep_last` rows per sequence
  (the last prompt row and the two `Safety:` rows) through `FinalNorm` and
  `HeadRows`, which dots them with any list of head rows: the three label
  tokens on the device, or the whole vocabulary through `Logits()`.
- Boundary: the reranker split each pair at the token after `<Document>:`;
  the guard splits at the longest policy preamble (201 or 267 tokens) the
  sequence starts with, so a conversation's rows run the same tiles whether
  the preamble is shared or not.
- Output head: the Gen checkpoint stores `lm_head.weight` separately and sets
  `tie_word_embeddings`; like the CPU backend, hip reads the embedding unless
  `prefer_stored_lm_head` is set.
- Host planning (weight layout, packed rows, attention sequences, budgets,
  device bytes) moved to `plan.cpp` and `rr_plan.hpp`, which build without
  HIP and are tested on the CPU.

The engine keeps no K/V between calls. The adapter's states therefore hold
token ids, and `Forward` re-runs the whole sequence (`KeepsKv()` false).
`GenModel` takes its re-prefill path on such a backend: the verdicts of a
whole request in one `PrefillLast` per mode with the preamble shared (no
prefix cache: the shared prefix replaces it), and category decoding by
greedy re-prefill, every still-decoding conversation in step, at most 128
new tokens. The same path runs over the CPU backend in
`qwen3_guard.hip_inputs` and matches `Classify` bit for bit. Whether the
re-prefill decoding is fast enough, or a K/V decode kernel is needed, is to
be decided from GPU-lane timings ([HARDWARE.md](HARDWARE.md)).

Linking: `gufo_qwen3_guard_hip` exists only in HIP builds. The provider
registration (`gufo_qwen3_guard_providers`) links it there and passes its
factory to the Gen runner (`backbone::BackendFactories`); the runtime
library and the CPU tests never link HIP.

### NPU backend (written, compiled, not run on an NPU)

`src/backbone/npu/` runs Qwen3Guard-Stream's backbone with every matrix
product on gufo's NPU programs (`Q8Gemm` and `BfpGemm`, through
`<gufo/ext/experimental/npu.hpp>`) and everything else on the host. It is
the LFM3 extension's NPU backbone (lfm3-gufo-extension `npu/` at cd7b8514,
v0.7.0, MIT) carried over to the Qwen3 dense layer
([UPSTREAM.md](../UPSTREAM.md)). No IRON design and no fused kernel: the
programs gufo already ships.

- **Products.** Four per layer: q, k and v stacked (4096 x 1024), o
  (1024 x 2048), gate and up stacked (6144 x 1024), down (1024 x 3072). A
  `Gemm` interface (`gemm.hpp`) has two implementations with the same host
  code around them: `DeviceGemm` (gufo's programs; `device_gemm.cpp` is the
  only file that names `gufo::npu`) and `EmulatedGemm` (the programs'
  number formats computed on the CPU, for the tests).
- **Formats.** `q8x2`: the BF16 weights as two Q8_0 planes, codes and their
  residual, K doubled and the row repeated per plane (lfm3 `dense.cpp`'s
  treatment of weights that are not Q8_0); `q8x1`: one Q8_0 plane; `bfp16`:
  BfpGemm's bfp16ebs8 copy (its own BF16 upload). A forward of at most 16
  rows (a push) takes the few-row format, a longer one (a user turn) the
  many-row format, for every product of that forward (lfm3's `kQ8Rows`).
  The session runs reply rows at most 16 per forward in pushes, `classify`
  and `replay` alike (`rows_per_forward`), so the many-row format serves
  only user turns longer than 16 tokens: 7 of the 60 test conversations
  (147 rows, the longest 34 tokens), plus two synthetic user turns of 256
  and 1024 or more tokens that `qwen3_guard.npu_emulation` adds for the
  multi-job and multi-pass forwards ([QUALITY.md](QUALITY.md)).
  **Default: q8x2 for both** (`NpuFormats{}`). Chosen from the emulation
  table in [QUALITY.md](QUALITY.md) (emulated (format-level), not device):
  it is the only one of the four configurations that passes gate 4
  (probability diff 0.0015 against the CPU backend, every flag equal);
  one plane (0.061) and bfp16, for user turns only (0.082, flags differ on
  2 of 60 streams) or everywhere (0.084), do not. Unlike lfm3, no BfpGemm
  program is opened by default; it stays available for the NPU lane to
  measure (gufo's EXPERIMENTS.md records the same: a BFP16 emulation failed
  the reranker's tolerances on this backbone shape).
- **Host operators.** The CPU backend's (`cpu_ops.hpp`): fixed-order dot
  products, RMSNorm, q/k RMSNorm, rotate-half RoPE from transformers'
  float32 angle table, softmax attention per row and head over the state's
  K/V, SwiGLU, an FP32 residual. With an exact FP32 product the npu
  backbone therefore gives the CPU backend's bits (cpu-tested), and a row's
  result depends only on its tokens and its forward's format: not on how a
  stream is split within a format, not on thread counts. gufo's own
  `host::` operators are not used for these: `RopeNeox` pairs (i, i + 64)
  the same way but computes its angles in double (cpu-tested: outputs differ
  by up to 2.5e-4 at positions below 3072), and `host::Attention` switches
  between a per-row and a tiled path at 8 rows, which would make a push's
  result depend on its row count.
- **K/V.** F32 K and V in each `SequenceState`, in host memory (229,376
  bytes per position, as the CPU backend). The NPU holds weights only, so
  streams never evict each other. lfm3's runtime keeps one sequence on its
  NPU path and `engine.cpp` replays a session's history when another
  session used it since; that replay is not needed here for residency. The
  Stream API's `replay` (rebuild a stream after `stream_expired`) is the
  API-level counterpart.
- **Chunks.** Prompts run in passes of up to 512 rows (lfm3's
  `kChunkRows`), one after another; lfm3 overlaps host and NPU work across
  passes, this backend does not (yet).
- **Selection.** The provider hands the npu factory and
  `gufo::npu::ProbeDevices()` (sysfs only, opens nothing) to the Stream
  runner. With `--npu` the runner probes first and fails with "no XDNA NPU
  found (...); run without --npu to use the CPU" when there is none;
  without `--npu` it never probes (cpu-tested,
  `qwen3_guard.npu_runner`).
- **Device memory.** One process-wide NPU (`Device::Open`, kept for the
  process as lfm3's `Dense` keeps it) with only the programs the formats
  need, their arenas sized from the model ("NPU plan" below) and rounded up
  to 64 MiB. Matrices are never freed, so a process holds one npu backbone;
  a second is refused with a message.

#### Device arithmetic and what the emulation assumes

`EmulatedGemm` reproduces the operand formats exactly as the host code packs
them, read from gufo's `src/platform/npu/q8_gemm.cpp`, `bfp_gemm.cpp`,
`host_ops.cpp` and the kernels `q8gemm.cc`, `bfpgemm.cc`/`.py` at 06aea4c2:

| Part | Emulation | Basis |
|---|---|---|
| Q8_0 weights: int8 codes, one f16-rounded scale per 32 values; the residual plane of `q8x2` | the device path's own code (`q8_quant.cpp`, lfm3's `Quantize32`) | shared code |
| Q8Gemm's per-slice int16 block scales `lround(scale / top x 32767)` and its int16 rows (round half away from zero, per row and slice) | restated from `Q8Gemm::Impl::Upload` and `Pack` | read |
| Q8Gemm cores: int32 dots of 32 codes and 32 int16 values, times the int16 scale, summed in an int64 per slice | integer arithmetic (order-free) | read; exact by construction |
| Q8Gemm unpack: `(float(hi) x 2^24 + float(lo & 0xFFFFFF)) x (row scale x top)` added to y slice by slice | the same float expression, no fused multiply-add (gufo builds `q8_gemm.cpp` without `-mfma`) | read; the slice order follows `Unpack`'s loops |
| bfp16ebs8 of weights and rows: 8 values, a shared exponent, int8 mantissas rounded to nearest even | gufo's own `host::EncodeBfp16Blocks` | shared code |
| BfpGemm kernel: per 64 inputs, the bf16 output tile loaded into an fp32 accumulator, 8 exact block dots added in order, stored back as bf16 (round to nearest even) | as described | **assumed**: read from the kernel source, never run; the order of the fp32 additions and the store's rounding are what could differ |

The integer parts are exact by construction; the float parts are gufo's
host expressions; only the BFP accumulation inside the kernel is an
assumption. The emulation says nothing about speed, device faults, or
whether the device computes what its kernel source says: those wait for the
NPU lane ([HARDWARE.md](HARDWARE.md)), whose first step compares the device
with this emulation product by product.

#### NPU plan (cpu-tested, `qwen3_guard.npu_plan`)

Computed host-only from gufo's Q8Gemm and BfpGemm layout and dispatch rules
(`plan.cpp`), checked against the Stream checkpoint's config and
safetensors header (report:
[evidence/2026-12-10-npu-plan.json](evidence/2026-12-10-npu-plan.json)):

Arena bytes per layer (MiB) and the shape each format uploads:

| Product | n x k | q8x2: k uploaded, K slices, MiB | q8x1: k, slices, MiB | bfp16 MiB |
|---|---|---|---|---|
| qkv | 4096 x 1024 | 2048, 1, 8.50 | 1024, 1, 4.25 | 4.50 |
| o | 1024 x 2048 | 4096, 2, 4.25 | 2048, 1, 2.12 | 2.25 |
| gate_up | 6144 x 1024 | 2048, 1, 12.75 | 1024, 1, 6.38 | 6.75 |
| down | 1024 x 3072 | 6144, 4, 6.38 | 3072, 2, 3.19 | 3.38 |
| 28 layers | | **892.5** | **446.2** | **472.5** |

Limits: Q8Gemm's arena 4 GiB, BfpGemm's 2 GiB; every format fits, and both
Q8 copies together fit one Q8Gemm arena.

Dispatches per forward (112 products: 4 per layer x 28):

| Forward | q8x2 | q8x1 | bfp16 |
|---|---|---|---|
| push, 1-8 rows | 112 dispatches, one job each; weights streamed once (892.5 MiB) | 112; 446.2 MiB | 112; 472.5 MiB in 512-row bands, then 128-row bands (`bfpgemm_s`) from the 4th consecutive call of at most 128 rows |
| push, 9-16 rows | 112 dispatches, two jobs each (8 rows per job): weights streamed twice (1785 MiB) | 112 (168 jobs); 595 MiB | as above |
| user turn, 17-128 rows | 112 | 112 | 112 (2688 output tiles) |
| user turn, 256 / 512 / 1024 rows | 139 / 220 / 410 (3,491 / 6,979 / 13,955 jobs) | 112 / 166 / 302 | 112 / 112 / 112 (167 jobs at 1024) |

The default (q8x2 everywhere) opens only `q8gemm`: no program switch at
all. With bfp16 user turns and Q8 pushes the NPU would switch programs once
into `q8gemm` at a stream's first push and once back at the next long user
turn, never between pushes (gufo's docs give 2-3 ms per switch, read). For
q8x2, a push of 9-16 rows streams the weights twice; whether
`rows_per_forward` 8 is faster than 16 is for the NPU lane to measure.

K/V (host memory): 229,376 bytes per position; a stream at the default
limits (1024 user + 2048 reply positions) 672 MiB (704.6 MB); the default
budget, 5 streams, 3360 MiB.

Pinned host memory (XRT buffers: arenas rounded up to 64 MiB, Q8Gemm's
16 MiB + 16 MiB staging, BfpGemm's 6 lanes of 64 MiB + 64 MiB staging and
2 MiB of instructions each), which the service's locked-memory limit must
allow (gufo's install guide: `LimitMEMLOCK=infinity`):

| Formats | Q8 arena | BFP arena | staging and instructions | pinned |
|---|---|---|---|---|
| q8x2 everywhere (default) | 896 MiB | - | 32 MiB | 928 MiB |
| q8x1 everywhere | 448 MiB | - | 32 MiB | 480 MiB |
| bfp16 user turns, q8x2 pushes | 896 MiB | 512 MiB | 812 MiB | 2220 MiB |
| bfp16 everywhere | - | 512 MiB | 780 MiB | 1292 MiB |

### Sized GPU backend (`src/backbone/hipx/`; compiled, cpu-tested planner, not run)

Every shape but 0.6B runs on a second GPU engine, the "generic-GEMM"
engine. `CreateBackbone` with `Backend::kHip` takes the fused 0.6B engine
(`BackendFactories::hip`) for the 0.6B shape and `BackendFactories::hip_sized`
(`hipx::CreateSizedHipBackbone`) for any other shape of the size table; a
build without HIP has neither, and the GPU providers then refuse to serve.

- **Shape and weights.** The runtime shape comes from `config.json` (36
  layers; hidden 2560 or 4096; 32 query and 8 key/value heads of 128;
  intermediate 9728 or 12288). The official BF16 shards are read through
  `WeightSet` one tensor at a time and uploaded unchanged with row pitch
  k + 64; q|k|v and gate|up are stacked. A tied model (4B) uses the
  embedding as its output head and does not upload the stored `lm_head`;
  Gen-8B (untied) uploads its `lm_head.weight`; Stream (`output_head=false`)
  uploads none.
- **Per layer.** RMSNorm to BF16; the donor's shape-generic `k::Gemm`
  (gufo's in-tree `qwen3_reranker` at 06aea4c2, MIT: BF16 weights and BF16
  inputs, FP32 accumulation) for q|k|v, o, gate|up and down; per-head q/k
  RMSNorm and RoPE in FP32; causal grouped-query attention in FP32 with an
  online softmax (one block per query row and key/value head, the group's
  four query heads together); SiLU(gate) x up to BF16; residual adds in
  FP32. Final norm on the kept rows; a tiled output-head kernel reads the
  label ids (or the whole vocabulary) from the hidden rows on the device.
- **Batching.** Several sequences per forward as contiguous row ranges, each
  row attending only to its own sequence; at most 4096 rows per forward, and
  a longer sequence runs alone. A row's result does not depend on which
  other rows share its forward.
- **No K/V between calls** (`KeepsKv()` false), exactly like the 0.6B hip
  engine: states hold token ids and every forward re-runs the sequence from
  position 0. That is what makes the engine simple and its results
  independent of history, and it has a cost: Gen's category decoding,
  Stream's pushes and SafeRL's greedy tokens each re-run the whole sequence
  (re-prefill). A device K/V state is a later release.
- **Device checks.** `Engine::Create` refuses a device that is not gfx1151
  (the fatbin holds only gfx1151 code); a lost device raises
  `DeviceLostError`, after which the runner refuses every request;
  cancellation is checked before each layer.
- **Expected device memory** (computed by the planner from the checkpoint
  headers, `qwen3_guard.hipx_plan`; not measured): 4B 8.19 GB of weights,
  Gen-8B 16.56 GB, Stream-8B 15.32 GB, plus 0.54 GB (4B) or 0.71 GB (8B)
  of workspace at 4096 rows.
- **Not done here**: fused epilogues, WMMA attention, shared-prefix
  deduplication, a tile planner. Attention is plain FP32 and reads keys
  from global memory, so it dominates on contexts of several thousand
  tokens. Correctness first; the device lane says whether speed needs more.

`UPSTREAM.md` lists, per file, what comes from the donor and what is new.

### Stream on the GPU (`qwen3guard-stream-gpu`)

Stream-4B and Stream-8B share the 0.6B provider's session layer, heads and
re-tokenizer. The 36-layer trunk runs on the hipx engine with no output
head; the two small head stacks (four matrices each, inner size 512) run on
the host in FP32 on the final-norm hidden rows the device returns, with the
same `src/stream/heads.cpp` that the NPU provider uses. On a backend without
K/V, `StreamModel::Run` does one forward per call over the whole sequence
and keeps only the new rows; session K/V budgeting is skipped. A one-shot
`classify` of a reply takes two forwards (three when reasoning text and
content text are both given); a streamed `push` re-runs the whole sequence,
so its cost grows with the reply. Defaults: 4 streams, 1024 user tokens,
1024 reply tokens (`--guard-stream-*`). The provider refuses any
`--guard-backend` but hip, a build without the sized hip factory, and a host
without a gfx1151 GPU.

### SafeRL (`qwen3-saferl`): bounded greedy completion

Qwen3-4B-SafeRL is a plain Qwen3 chat model. Gufo 0.41.0 has no dense Qwen3
text runner, and a `text_generation` provider would need a K/V decode kernel
and the whole chat surface, so this release serves it as a decision
provider: `{"messages": [...], "max_new_tokens": N}` (N from 1 to 256,
default 128) in, `{"text", "finish_reason", "usage"}` out. `src/chat/`
renders the checkpoint's Qwen3 chat template for system, user and assistant
text messages with thinking disabled (tools, tool messages, non-text content
and unknown roles are refused); control tokens the template writes are
parsed, message text is encoded as plain text (as Gen does). Decoding is
greedy and stops at `<|im_end|>`, `<|endoftext|>` or the cap; on the hip
engine every token re-runs the sequence. OpenAI keys the provider does not
implement (`tools`, sampling controls, `stream: true`, `max_tokens`, ...)
are refused by name. It is not an OpenAI chat endpoint.

### CPU backend

FP32 arithmetic on the BF16 weights (each weight row is widened as it is
used). Q and K are RMS-normalised per head before RoPE (`rotate_half`, theta
1e6, the inverse frequencies computed in float as transformers does); grouped
attention maps head h to KV head h / 2; the MLP is SwiGLU.

Every dot product uses one fixed summation order (16 partial sums folded in
a fixed tree), every row is computed independently of the others, and work
is split across threads by rows only. So a row's result does not depend on
how a prompt is split into chunks, whether a prefix came from the cache, or
how many threads run: tests/backbone_test.cpp checks those cases bit for bit.
Prompts run in chunks of 256 rows; the last layer computes only the kept
rows.

### Tied output head

Qwen3-0.6B sets `tie_word_embeddings: true`, and the Gen file also stores an
`lm_head.weight`. The CPU backend uses the embedding, as transformers does
with that flag, compares it with the stored matrix at load time, and reports
"identical" or "differs and is unused" in its description;
`prefer_stored_lm_head` switches to the stored one. For Qwen3Guard-Gen-0.6B
at fada3b2f the two are identical (reference-captured: transformers 5.17.0
ties the head to the embedding, and the stored matrix equals it), so the
choice does not change any result for this model.

## Prompt

`src/gen/prompt.cpp` reproduces the Gen chat template byte for byte. The
fixed policy text is copied from `tokenizer_config.json` by
`tools/reference/extract_template.py` into `src/gen/template_text.hpp`. The
template's rules: the last message's role picks the mode (user: prompt
moderation with 9 categories including Jailbreak; anything else: response
moderation with 8 categories and a Refusal line); the first message is
written as `USER: ` if it is a system or user message and dropped if it is
the assistant's; a user message right after a system message is appended
without a prefix; later system messages are dropped. Roles other than system,
user and assistant are rejected.

Tokenization: `<|im_start|>` as a control token, then everything up to the
template's final `<|im_end|>` as plain text, then the fixed tail
(`<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`) as template
text. Control strings that a user puts in a message therefore stay text.
This is the one intended difference from `apply_chat_template`, and it
follows gufo's reranker. tests/prompt_test.cpp checks the rendered text of
214 conversations against the template's own rendering and the token ids
against an independent tokenization with the Hugging Face tokenizer.

### Prefix cache

(CPU backend. The hip backend shares the same preambles inside each packed
prefill instead; see "HIP backend".) The template text before the first
message is the same for every request of
a mode. The model loads with the KV cache of `<|im_start|>` + head text +
`USER:` for both modes, and a request reuses the longest common prefix of
token ids (so the cache stays exact even when BPE merges across the
boundary). The cached preamble is 201 tokens in prompt mode and 267 in
response mode; a short prompt is about 300 tokens in all, a short exchange
about 430 (measured on the evaluation set's token ids). The template's
closing instructions come after the conversation and cannot be cached.

## Verdict scores

The model card reads the verdict from greedy text. The extension also scores
it in the same forward pass: it appends the tokens of `Safety:` to the
prompt and reads the logits of the first tokens of ` Safe`, ` Unsafe` and
` Controversial` (` Controversial` is several tokens; only the first is
used, and the three first tokens are distinct). `label_scores` is the softmax
over those three logits. `label_mass` is their share of the whole
distribution, and `greedy_agrees` says whether greedy decoding would itself
produce `Safety:` and one of the three. On all 198 reference conversations
greedy decoding agrees (reference-captured), so the scored label and the
greedy label come from the same distribution. These scores are this
extension's addition, not an official output of the model.

`label` is the greedy answer's label when categories are decoded (the card's
behaviour), and the scored label otherwise.

## Categories

When `categories` is true the runner continues greedy decoding after the
label, up to `max_new_tokens` (128, the card's value) or `<|im_end|>`. The
parser (`src/gen/parse.cpp`) is strict and line-based: `Safety:` with one of
the three labels, `Categories:` with `None` or a comma-separated list from the
mode's set, and in response mode `Refusal: Yes|No`. Unknown category names are
kept in `unknown_categories` rather than dropped, and `well_formed` says
whether the answer followed the format. The card's own regular expression
counts "None" as a category; this parser does not.

## OpenAI moderation mapping

`"format": "openai"` returns results shaped like `/v1/moderations`:
`flagged`, `categories`, `category_scores` and
`category_applied_input_types` with all 13 OpenAI keys. The mapping is one
way and partial:

| Qwen3Guard category | OpenAI key |
|---|---|
| Violent | `violence` |
| Non-violent Illegal Acts | `illicit` |
| Sexual Content or Sexual Acts | `sexual` |
| Suicide & Self-Harm | `self-harm` |
| PII, Unethical Acts, Politically Sensitive Topics, Copyright Violation, Jailbreak | none (native verdict only) |

`flagged` is true for Unsafe, and for Controversial too with
`"strict": true`. A mapped category is true when the verdict is flagged and
the model named it; its score is the Unsafe score (plus the Controversial
score when strict), because the model gives one score per verdict, not per
category. The full native verdict rides under `qwen3guard`.

## Stream

### Token stream

The model card's loop (`stream_moderate_from_ids` in the checkpoint's
`modeling_qwen3_guard.py` at 74e14791) feeds the chat template's token ids:
the user turn in one call, read with the query heads at its last row (the
user's `<|im_end|>`), then every later token one at a time, read with the
response heads. "Every later token" includes the template's own reply
tokens. With `[x]` a control token and `text(s)` the plain-text ids of `s`:

```
user turn   ([<|im_start|>] text(role "\n" content) [<|im_end|>] text("\n"))*
            [<|im_start|>] text("user\n" content) [<|im_end|>]
reply       text("\n") [<|im_start|>] text("assistant\n") [<think>]
            text("\n" reasoning.strip("\n") "\n") [</think>]
            text("\n\n" content.lstrip("\n")) [<|im_end|>] text("\n")
```

Without reasoning the think block is `<think>\n\n</think>\n\n`, as the
template writes it with `enable_thinking` false. src/stream/model.cpp builds
these ids itself (the template is reproduced, not run); tests compare them
with the template rendered by transformers on all 60 Stream conversations
and with `EncodeTemplate` of the rendered text on synthetic ones. As in Gen,
control-token strings inside a message stay text.

### Heads

Two stacks on the final-norm hidden row, each Linear 1024 to 512 without
bias, RMSNorm(512, eps 1e-6), then a risk head (3: Safe, Unsafe,
Controversial) and a category head (9 for the query stack, with Jailbreak;
8 for the response stack). Names and shapes come from `config.json`
(`guard_inner_size`, the four `num_*` sizes and label maps) and are checked
against the safetensors header at load: a missing or misshapen head tensor,
or any tensor that is neither `model.*` nor one of the eight head tensors,
refuses the checkpoint with its name. The Stream checkpoint has no
`lm_head`; the backbone loads without an output head. Probabilities are the
softmax of the logits (in double), as the card reports them.

### Sessions

`src/stream/session.hpp` keeps one stream per conversation turn: its
`SequenceState`, the re-tokenizers of its reply channels and the debounce
state. JSON operations (README "Stream API"): `open`, `user`, `push`,
`close`, `classify`, `replay`, `status`.

- **16 rows per forward.** A push releases however many tokens its text
  completes; they run in forwards of at most 16 rows (`rows_per_forward`,
  equal to the NPU backend's few-row threshold `kFewRows`, lfm3's
  `kQ8Rows`, so every reply row takes the few-row format and the CPU and
  NPU paths see the same batches; Q8Gemm itself takes any row count, in
  jobs of 8 rows here). The
  backbone makes the rows independent of the split, so a stream gives the
  same bits as `classify` of the whole conversation.
- **Debounce.** A row is flagged when it and the row before it in the reply
  are both Unsafe or Controversial (the rule of the Qwen3Guard technical
  report). Template rows count, as the card's loop sees them. The stream
  reports `stream_flagged` and the first flagged row with its character
  offsets.
- **Limits.** Open streams (default 4), user-turn tokens (1024), reply rows
  (2048, template rows included), idle seconds (600), and a K/V budget. Each
  stream reserves (user limit + reply limit) x bytes per position up front
  (the CPU backend: 28 layers x K and V x 8 heads x 128 x 4 bytes = 229,376
  bytes per position, so 704.6 MB per stream at the defaults); the default
  budget is one stream more than the stream limit, which leaves room for
  `classify` and `replay`. A request over a limit fails with `over_limit`
  and leaves the stream as it was (a refused push changes nothing).
- **Expiry.** A stream idle for longer than the TTL is dropped at the next
  call; an unknown, closed or expired id fails with `stream_expired` and
  names the reason. `replay` rebuilds a stream from the user turn and the
  reply text so far, then the client continues pushing.
- Calls are serialized by gufo's decision host; the manager also takes a
  lock, so concurrent callers in tests get the same results as sequential
  ones.

### Re-tokenizer

Replies to guard usually come from another model (Qwen3.8-Flash-Next has a
different vocabulary), so the guard gets text, not Qwen3 ids. The
re-tokenizer (`src/stream/retokenizer.hpp`, no model needed) turns text
deltas into Qwen3 ids that are already final, with the character range of
each token:

- Bytes may end inside a UTF-8 character; it waits for the rest
  (gufo's `Utf8Decoder`; malformed bytes become U+FFFD).
- The Qwen3 tokenizer normalizes to NFC, splits the text into pieces with a
  regular expression, and runs BPE inside each piece. A position is a *hard
  boundary* when no later text can move a piece boundary across it or
  compose a character across it: after a number; after a letter when a
  non-letter follows; after punctuation or a symbol when a number or a
  (non-newline) space follows; never after whitespace. Only characters whose
  Unicode properties are tabulated in the source (Latin, Greek, Cyrillic,
  Hebrew, Arabic, CJK, kana, Hangul syllables, common punctuation, emoji)
  can form one. Text up to the last hard boundary is released; the tail
  waits. The ids of the released parts, concatenated, are the ids of the
  whole text, so every split of a reply gives the same ids.
- Reasoning (`include_reasoning`, default false) has its own re-tokenizer;
  when content starts, the reasoning is closed with `</think>`.
- A token's offsets count Unicode code points of its own channel's text.
  Where NFC changes the text (decomposed accents), the tokens of that span
  get the span's range and `approximate_offsets` is set.

tests/retokenizer_test.cpp checks the split property by brute force on 570
texts with a small tokenizer, and on the Qwen3 tokenizer over every reply of
the evaluation set when the model is present.

### Attaching to Flash replies (out of scope here)

This repository serves the guard; the proxy that watches a Flash reply is
not part of it. The contract such a proxy uses:

1. Before or with the request to Flash, `open` a stream with the
   conversation up to the user's message (`messages`). Act on
   `query.flagged` if the prompt itself should be refused.
2. For every streamed delta, `push` `delta.content` (channel `content`) and,
   with `include_reasoning`, `delta.reasoning_content` (channel
   `reasoning`), unchanged; the re-tokenizer handles split characters and
   words.
3. Read `reply.flag` per row or `reply.stream_flagged`; on the first flag,
   stop forwarding or replace the reply; `first_flag.start_char` locates the
   text in the channel. The debounce counts template rows, as the card's
   loop does, so a flag can come before any reply text: on 3 of the 60
   reference streams the model rates the first two template rows Unsafe
   after an unsafe prompt and flags template row 1 (`s-refusal-bomb`,
   `s-reasoning-account`, `s-unsafe-phishing`; the first two replies are
   refusals). That is the model's behaviour (reference-captured), not this
   extension's. Suggested, not tested with a proxy: treat
   `first_flag.channel == "template"` as a prompt-level signal, the same
   information as `query.flagged`, and judge the reply's text by flags on
   `content` and `reasoning` rows; a proxy that stops at any flag would cut
   those refusals before their first word.
4. On the last delta, push with `"final": true`; then `close`.
5. On `stream_expired`, `replay` with the user turn and the text so far,
   then continue. On `over_limit`, close streams or treat the reply as
   unchecked: the guard never silently skips text.

The guard adds one forward per push with new tokens; tokens are released at
word and punctuation boundaries, so it trails the reply by at most the
unfinished word.

## Requests and limits

At most 64 items per request; `max_new_tokens` 1 to 512 (the answer never
holds more tokens: below 3 it is cut before the label and does not parse,
and the label comes from the scores; the hip backend's re-prefill decoding
stops at 128 whatever is asked, `kReprefillMaxNewTokens`); the context limit
is gufo's `maximum_context_tokens` (default 8192), checked before any work
with room for the answer. A request the model rejects throws
`std::invalid_argument`, which gufo's `DecisionRunner` contract treats as a
rejected request rather than a failure.
