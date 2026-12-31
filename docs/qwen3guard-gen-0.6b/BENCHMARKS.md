# Qwen3Guard-Gen-0.6B benchmarks (qwen3_guard 0.3.3)

AMD Strix Halo (Radeon 8060S, gfx1151, XDNA NPU, 125 GiB unified memory), balanced power
profile, Gufo 0.46.0 (`bfb658d4`) built with Nix with the `qwen3_guard 0.3.3` extension at
`880ec8debaf05afbbf28a815f2231992ad871a64` as a module. Model: `Qwen/Qwen3Guard-Gen-0.6B` at revision `fada3b2f` (official BF16 safetensors), served on the GPU (gfx1151).
Measured on 31 December 2026. The configuration is
[artifacts/bench.json](artifacts/bench.json) and the results are
[benchmarks.json](benchmarks.json).

This model does not take the generic questions of Gufo's decision benchmark
(`state` and `noul`, `choice` and `score` questions): the provider refuses them
with HTTP 400. The requests were therefore sent in the model's own shape, `{"input": ...}` (prompt moderation, categories on), which returns the verdict, the label scores and the categories,
with the text of the standard decision requests (a different ticket number
in each), by a small client script, one request at a time: one warm-up and the median
of ten timed requests per row, then filed with `model-bench record` in the suite `ops`, not `requests`, which is the suite of Gufo's canonical cells (see Declined requests). One request
is one decision. The standard 16-question, picture and recording points are
marked unsupported with their reasons. The tables ran one at a time while no other
benchmark job and no model download was running on the host.

<!-- bench:ops -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | 153.39 | 6.5 | 2,204 |
| text | 512 | 1 | 258.85 | 3.9 | 3,326 |
| text | 4,096 | 1 | 1,471.02 | 0.7 | 3,237 |
| text | 512 | 16 | N/A | N/A | N/A |
| image | 32 | 1 | N/A | N/A | N/A |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->

Cold loading: launch to the first successful readiness probe, with the page
cache dropped (`sync; echo 3 > /proc/sys/vm/drop_caches`) before each of three
launches (median). Gufo reports `load_completed` before it listens, so the
weights are loaded when readiness is reached.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| BF16 safetensors, GPU | 0.86 |
<!-- /bench -->

Peak device-global HIP memory used (`hipMemGetInfo`, sampled every 100 ms) over three rounds of the 4,096-word request, minus the use before the server started.

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| text | 1.92 |
| image | N/A |
| audio | N/A |
<!-- /bench -->

## Not measured

Accuracy (see [QUALITY.md](../QUALITY.md)), concurrent requests, batches of several texts in one request, response moderation, the 4B and 8B Gen sizes, the Stream models and Qwen3-4B-SafeRL (this file is the 0.6B Gen model only), and a reference engine.

## Declined requests

Gufo's canonical decision requests (a ticket text with `noul`, `choice` and `score` questions, a picture, a recording) and its six standard examples are declined: the server refuses each of these 12 requests with HTTP 400 (`give exactly one of "input", "messages" or "conversations"`). The driver of gufo-org/gufo 7c21be70 sent the text points and the text examples once and found the refusal; the picture and recording requests were sent once as well, with the same result. They are not timed. Each point and each example carries its reason, and `samples/samples.json` was written by the driver, with no answers.

<!-- bench:requests -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | N/A | N/A | N/A |
| text | 512 | 1 | N/A | N/A | N/A |
| text | 4,096 | 1 | N/A | N/A | N/A |
| text | 512 | 16 | N/A | N/A | N/A |
| image | 32 | 1 | N/A | N/A | N/A |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->
