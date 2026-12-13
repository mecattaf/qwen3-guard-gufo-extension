# Registry entry (draft)

> Sized-models draft (2026-12-13): `qwen3_guard.json` here is the entry of
> open registry PR #84 (releases 0.2.0 and 0.1.0, licence `MIT AND
> Apache-2.0`, catalogue fields as there) with the next release added on top.
> Its `version`, `revision`, `digest` and the end of its `notes` are
> placeholders that the filer sets: the version is the next minor above
> `main`'s `extension.json`, the repository's tags and the PR; the revision is
> the tagged public commit; the digest comes from `tools/registry.py digest`
> on a clean fetch of it. The filer also keeps in the notes, in
> `extension.json` and in `models.lock.json` only the models whose GPU gates
> passed, then runs `tools/registry.py index`, `check` and `verify
> qwen3_guard`, and moves the entry to the PR's `extensions/qwen3_guard.json`.
> Changed from #84 besides the release: `description` names the new models,
> and `base_model` is `Qwen3Guard 0.6B, 4B, 8B` (Qwen3-4B-SafeRL shares the
> Qwen3-4B body of Qwen3Guard-4B). `quantization` stays `["BF16", "Q8_0 x2
> (NPU)"]`: the larger models run their BF16 weights as published. As before,
> an entry cannot name the commit that contains it, so this file is removed
> (or left as a draft) in the release commit.

> Release note: the draft entry `qwen3_guard.json` that this file describes was removed at 0.1.0. An entry cannot name the commit that contains it; the final entry is `extensions/qwen3_guard.json` in gufo-org/gufo-extension. The draft's notes below are historical.


`qwen3_guard.json` is the entry this extension would add to
gufo-org/gufo-extension as `extensions/qwen3_guard.json`. It is a draft and
has not been submitted.

Catalogue fields (required since the registry's rule #71, commit
`8790aee`, 2026-12-10), with what they rest on:

| Field | Value | Why |
|---|---|---|
| `base_model` | `Qwen3Guard 0.6B` | the extension serves Qwen3Guard-Gen-0.6B and Qwen3Guard-Stream-0.6B, two heads on one Qwen3-0.6B body; the registry's examples name a model and its size (`Qwen3-Embedding 0.6B`, `Nemotron 3.5 ASR Streaming 0.6B`) |
| `quantization` | `BF16`, `Q8_0 x2 (NPU)` | the served weights are the official BF16 safetensors, run in FP32 on the CPU and in BF16 on the GPU; the NPU backend (`--npu`, Stream only, measured on an XDNA NPU) converts them at load into two Q8_0 planes (`q8x2`, docs/DESIGN.md "NPU backend"). The other formats (`q8x1`, `bfp16`) exist only in the tests; no option selects them |
| `drafting` | `[]` | no provider declares `speculative` in `extension.json`, and nothing decodes speculatively |
| `image_input` | `false` | text only |
| `variant_of` | absent | no core extension or registry entry serves Qwen3Guard |

If reviewers prefer `quantization` to name only checkpoint formats, `["BF16"]`
alone is the other truthful reading; the NPU entry is there because the
catalogue compares builds by what they compute with.

Measured on 2026-12-11 with the registry's own code at `8790aee`
(extracted with `git archive`, no clone changed): `validate()` reports no
error or warning for this entry, `drafting_error()` none against
`extension.json`, `tools/registry.py index` then `check` pass with the
registry's 27 entries plus this one ("PASS: 28 extension entries and
index.json"), and `verify qwen3_guard` passes at the named revision
([evidence](../docs/evidence/2026-12-11-registry-8790aee.txt)).

`revision` names the last commit before the one that records it (this
directory is part of the tree, so a commit can never hold its own digest),
and `digest` is that commit's digest: computed with the registry's
`tools/registry.py digest` (gufo-org/gufo-extension at 8790aee) on a clean
fetch of the revision (`git init`, `fetch --depth 1`, as the registry's
`verify` does). The entry names 329b0a3 (the fix pass of 2026-12-11) with
digest `sha256:364cffd6...bde84137e`; `verify qwen3_guard` at 8790aee
fetches it and finds that digest (measured, 2026-12-11,
[evidence](../docs/evidence/2026-12-11-registry-8790aee.txt); the private
source was fetched with the maintainer's read credentials). `gufo
extension install` of 329b0a3 was not run: the check that the SDK install
records the registry digest was made on the previous revision, 6de0bd31
(`sha256:51981832...dfeb99e`, equal in the install and in the registry
copy at c9fd7c57, measured 2026-12-10,
[evidence](../docs/evidence/2026-12-10-registry-readiness.txt)). At release:

1. Pick the release commit on `main` (or keep the one named), recompute
   `digest` the same way and put both in the entry; tag `v0.1.0` there.
2. Confirm `version`, `api_version` and `platforms` equal `extension.json`
   (`verify` does).
3. Make the repository public, install by URL into an empty store
   (`gufo extension install https://github.com/mecattaf/qwen3-guard-gufo-extension@<commit> --yes`)
   and record the result in docs/STATUS.md.
4. Open the registry PR touching only `extensions/qwen3_guard.json` and
   `index.json`, with [REVIEW.md](REVIEW.md) as the review notes.

The licence field is decided: `MIT AND Apache-2.0` (REVIEW.md, "Decided: the licence field"). Revision and digest above are stale (329b0a3) and are recomputed at filing.

Readiness against the registry's review list, as of 2026-12-10 (the
catalogue fields and the licence row: 2026-12-11):

| Item | State |
|---|---|
| Source licence: `MIT` in the entry, **open** (REVIEW.md: `MIT AND Apache-2.0`, or MIT with a written justification); model licences (Apache-2.0, weights not bundled, installed with `gufo model install` from the pinned official repositories) | written; the choice is the maintainer's |
| Catalogue fields of rule #71 (`base_model`, `quantization`, `drafting`, `image_input`) | measured: `validate()`, `drafting_error()`, `index` and `check` at `8790aee` (above) |
| Public surface only: `<gufo/ext/...>` headers, `gufo_ext_runtime`, for the GPU backend `gufo_ext_hip`, for the test-only NPU emulation `gufo_ext_core`; two experimental interfaces (`gufo::qwen_family` tokenizer, `gufo::npu`), declared in README | read, grep (REVIEW.md) |
| No downloads, process launching or environment reads in `src/`; tests read model paths from `GUFO_QWEN3_GUARD_*_MODEL` | grep (REVIEW.md) |
| `models.lock.json` in gufo's lock format; `tools/models/lock.py`'s offline check passes; its 18 files' SHA-256, sizes and revisions equal the the fetch tool acquisition manifests | measured |
| `gufo extension install` from a local checkout into an empty store | compiled (docs/STATUS.md) |
| Digest of a clean fetch of the named revision; `registry.py check` and `verify` | measured at 329b0a3 with the registry's code at 8790aee ([evidence](../docs/evidence/2026-12-11-registry-8790aee.txt)) |
| The same digest from `gufo extension install` | measured for the previous revision 6de0bd31 ([evidence](../docs/evidence/2026-12-10-registry-readiness.txt)); not rerun for 329b0a3 |
| Install by URL at a release commit | done for release 0.2.0 at filing (see the registry PR) |
| GPU (HIP) Gen backend | measured on gfx1151 (docs/STATUS.md "GPU runs, 2026-12-13") |
| NPU Stream backend | measured on an XDNA NPU, 2026-12-13: gate 4 passes and the device equals the emulation (docs/STATUS.md "NPU runs, 2026-12-13") |
| Review checklist | [REVIEW.md](REVIEW.md) |
| `gufo decide` with the installed module | Gen on the GPU and Stream on the NPU through `gufo serve decision`: measured (docs/STATUS.md); `--npu` failing clearly without an NPU: cpu-tested |
