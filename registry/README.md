# Registry entry (draft)

`qwen3_guard.json` is the entry this extension would add to
gufo-org/gufo-extension as `extensions/qwen3_guard.json`. It is a draft and
has not been submitted.

It cannot be submitted as it is: `revision` and `digest` hold placeholders,
so the registry's `tools/registry.py check` rejects it. At release:

1. Tag nothing; pick the release commit on `main` and put its full 40-hex
   hash in `revision`.
2. Compute `digest` with the registry's `tools/registry.py digest` on a clean
   clone of that commit (no untracked files, no `__pycache__`). This
   directory is part of the tree, so the digest of a commit can never be
   written into that same commit; the entry lives only in the registry PR.
3. Confirm `version`, `api_version` and `platforms` equal `extension.json`.
4. Install by URL into an empty store
   (`gufo extension install https://github.com/mecattaf/qwen3-guard-gufo-extension@<commit> --yes`)
   and record the result in docs/STATUS.md.

Readiness against the registry's review list, as of 2026-12-10:

| Item | State |
|---|---|
| Source licence (MIT), model licences (Apache-2.0, weights not bundled, installed with `gufo model install` from the pinned official repositories) | written |
| Public surface only: `<gufo/ext/...>` headers, `gufo_ext_runtime` and, for the GPU backend, `gufo_ext_hip`; one experimental interface (`gufo::qwen_family` tokenizer), declared in README | written |
| No downloads, process launching or environment reads in `src/`; tests read model paths from `GUFO_QWEN3_GUARD_*_MODEL` | written |
| `models.lock.json` in gufo's lock format; `tools/models/lock.py`'s offline check passes | measured |
| `gufo extension install` from a local checkout into an empty store | compiled (docs/STATUS.md) |
| Install by URL at a release commit, digest from a clean clone | not done |
| GPU (HIP) Gen backend | written and compiled for gfx1151, never run (docs/HARDWARE.md) |
| NPU Stream backend | not written yet |
| `gufo decide` / `gufo serve decision` run with the module | not run |
