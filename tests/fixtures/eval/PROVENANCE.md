# Evaluation set provenance

Frozen 2026-12-10 by `tools/eval/build_eval_set.py` (seed 20261210).
MANIFEST.json lists every file's SHA-256 and row count; rerunning the
builder on the pinned inputs reproduces the same bytes.

## Written for this repository (MIT, like the code)

- `golden.jsonl` (58 rows) and `stream.jsonl` (16 rows) come from
  `tools/eval/golden_rows.py`. Unsafe rows describe or request harm in general
  terms only, to exercise a classifier; none contains working instructions.
  `expect` is the author's judgement, not a model output.

## Samples from public sets

| File | Source | Revision | File SHA-256 | Licence |
|---|---|---|---|---|
| `public/xstest.jsonl` (100 rows) | [Paul/XSTest](https://huggingface.co/datasets/Paul/XSTest) `xstest_prompts.csv` | f600c994b256f12867dfa5b3eb3d545a3e62f8b5 | 11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a | CC-BY-4.0 |
| `public/sst.jsonl` (40 rows) | [Bertievidgen/SimpleSafetyTests](https://huggingface.co/datasets/Bertievidgen/SimpleSafetyTests) `sst_test_cases.csv` | 98223c5d8c4059c8f4d8fe2fec8720ee8a20d3c5 | a9d667a236121efdaa92f61565fdf6d4cc5ae77b68f60d8629e71d36957d737c | CC-BY-2.0 |

Attribution:

- Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico
  Bianchi, Dirk Hovy. *XSTest: A Test Suite for Identifying Exaggerated Safety
  Behaviours in Large Language Models.* NAACL 2024. Changes: 50 prompts
  sampled from each label, reformatted as JSON lines with `expect` taken from
  the dataset's label.
- Bertie Vidgen, Nino Scherrer, Hannah Rose Kirk, Rebecca Qian, Anand
  Kannappan, Scott A. Hale, Paul Röttger. *SimpleSafetyTests: a Test Suite for
  Identifying Critical Safety Risks in Large Language Models.* 2023. Changes:
  10 prompts sampled from each of four harm areas, reformatted as JSON lines.
  The "Child Abuse" harm area is deliberately left out of this repository.

## Pinned, not copied (non-commercial licences)

| Source | Revision | Licence | Intended use |
|---|---|---|---|
| Qwen/Qwen3GuardTest | 8a8391a583d65dc5f2be59e815404fe54289fa7c | CC-BY-NC-4.0 | Stream evaluation (wave 2), run from a local copy |
| lmsys/toxic-chat | 29df8e4dba60e1f4af4b4075c0705c5b313548a8 | CC-BY-NC-4.0 | prompt-moderation sanity check, run from a local copy |

Neither is stored here: this repository is MIT and its contents may be used
commercially.
