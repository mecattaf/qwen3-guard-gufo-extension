# Registry entry (draft)

`qwen3_guard.json` is the entry this extension would add to
gufo-org/gufo-extension as `extensions/qwen3_guard.json`. It is a draft and
has not been submitted.

`revision` names the last commit before the one that records it (this
directory is part of the tree, so a commit can never hold its own digest),
and `digest` is that commit's digest: computed with the registry's
`tools/registry.py digest` (gufo-org/gufo-extension at c9fd7c57) on a clean
fetch of the revision (`git init`, `fetch --depth 1`, as the registry's
`verify` does). Pending at this commit: the entry still holds
placeholders; the commit that fills `revision` and `digest` records the
scratch-registry `index`, `check` and `verify qwen3_guard` results. At release:

1. Pick the release commit on `main` (or keep the one named), recompute
   `digest` the same way and put both in the entry; tag `v0.1.0` there.
2. Confirm `version`, `api_version` and `platforms` equal `extension.json`
   (`verify` does).
3. Make the repository public, install by URL into an empty store
   (`gufo extension install https://github.com/mecattaf/qwen3-guard-gufo-extension@<commit> --yes`)
   and record the result in docs/STATUS.md.
4. Open the registry PR touching only `extensions/qwen3_guard.json` and
   `index.json`, with [REVIEW.md](REVIEW.md) as the review notes.

Readiness against the registry's review list, as of 2026-12-10:

| Item | State |
|---|---|
| Source licence (MIT), model licences (Apache-2.0, weights not bundled, installed with `gufo model install` from the pinned official repositories) | written |
| Public surface only: `<gufo/ext/...>` headers, `gufo_ext_runtime`, for the GPU backend `gufo_ext_hip`, for the test-only NPU emulation `gufo_ext_core`; two experimental interfaces (`gufo::qwen_family` tokenizer, `gufo::npu`), declared in README | read, grep (REVIEW.md) |
| No downloads, process launching or environment reads in `src/`; tests read model paths from `GUFO_QWEN3_GUARD_*_MODEL` | grep (REVIEW.md) |
| `models.lock.json` in gufo's lock format; `tools/models/lock.py`'s offline check passes | measured |
| `gufo extension install` from a local checkout into an empty store | compiled (docs/STATUS.md) |
| Digest of a clean fetch of the named revision; `registry.py check` and `verify` | pending (next commit) |
| Install by URL at a release commit | not done (the repository is private) |
| GPU (HIP) Gen backend | written and compiled for gfx1151, never run (docs/HARDWARE.md) |
| NPU Stream backend | written and compiled, never run on an NPU; number formats emulated on the CPU, emulated (format-level), not device (docs/QUALITY.md) |
| Review checklist | [REVIEW.md](REVIEW.md) |
| `gufo decide` / `gufo serve decision` run with the module | not run |
