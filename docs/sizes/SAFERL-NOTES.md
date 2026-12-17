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

## Text generation compatibility

In Gufo [API 0.3.111](https://github.com/gufo-org/gufo/blob/1669d55ce5bafff8d06dbdddb46647b247c36bf8/src/ext/text.hpp),
a `TextModelRunner` owns the prefill and decode steps separately. It binds
per-session state to the host cache, reconciles it after reuse and reports
resource claims. The SafeRL `Complete` function owns one local state for
the entire request, computes greedy top-1 itself and returns the completed
token list. Changing the capability in the manifest alone would neither
provide these methods nor preserve existing decision clients.

A future text provider should use a separate provider ID, keep the current
decision route available, and check chat-template tokenization, greedy
output, cancellation, checkpoint reuse and context limits against a cold
run on the same weights before advertising chat support.
