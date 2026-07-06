# Code Smells

## 2026-07-06 - DeepSeek batchsplit FP8 AOT drift

The `deepseek_batchsplit_fp8` AOT path does not currently lower cleanly for the
full `deepseek3-671b-batchsplit` config. The first full-shape blocker observed
was dense-prefix Qwix attention output sharding producing duplicate `fsdp` in
`P(('fsdp', 'expert'), None, 'fsdp')`. MoE-only probes also exposed surrounding
drift: the implementation hardcodes an `fsdp_transpose` activation axis that the
batchsplit config does not declare, the local `dot()` helper calls a Linen Qwix
module as though it were bound, and the local `AttentionOp` call site is missing
the current `inputs_positions` argument.
