# SafeRL provider notes (gs-saferl)

Deviations from the plan, recorded for the integration step:

1. The decoder always extends one state a token at a time. On a backend with `KeepsKv()` false (hip) `Forward` itself
   re-runs the sequence from position 0 (states hold token ids), so a separate re-run path would compute the same bits.
2. The request parser also refuses OpenAI keys it does not implement (`tools`, `tool_choice`, `functions`, `response_format`,
   sampling controls, `n`, `stop`, `max_tokens`, `stream: true`, ...) with an error naming the key. Use `max_new_tokens`.
3. `completion_tokens` counts generated tokens without the stop token; the text excludes it.
4. Tokenization: control tokens the template writes are parsed, every other run (role name, newline, message text) is encoded as
   plain text in one piece, as the Gen provider does. Text containing control strings therefore differs from
   `apply_chat_template` by design; the test checks im_start/im_end counts.
5. The parity test's "identical" count needs floor(10*N/12) (at least 1) cases; a divergence is excused only below a reference
   margin of 0.25.
6. The provider refuses `--guard-backend cpu` and npu, and a host without a gfx1151 GPU or without the sized hip factory.
   Measured for the missing GPU (2026-12-13, kit output `sized-serve-saferl-20261213T073326Z`): `gufo decide` with the GPU hidden
   exits 1 with "serves on the GPU (hip, gfx1151) only, and no usable device was found".
