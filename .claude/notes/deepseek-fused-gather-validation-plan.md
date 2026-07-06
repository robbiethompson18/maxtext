# DeepSeek Fused Gather Validation Plan

Date: 2026-07-06

## Context

PR #1 fuses sequential `expert` then `fsdp` `jax.lax.all_gather` calls in
`src/maxtext/models/deepseek_batchsplit_fp8.py`. The codepath is used by the
DeepSeek batch-split Qwix FP8 training path:

```text
use_batch_split_schedule=True
use_qwix_quantization=True
use_manual_quantization=False
quantization=fp8_full
decoder_block=deepseek
```

The real `deepseek3-671b-batchsplit` shape is not suitable for small TPU smoke
tests. Four or sixteen chips are useful for branch coverage and layout
correctness only; they are not enough for a meaningful full-671B training run.

## Validation Plan

1. Equivalence check

Run a small direct JAX test that compares each fused helper with the original
two-step gather for all three layouts used by `gather_weights()`:

- expert axis 1, fsdp axis 0
- expert axis 0, fsdp axis 2
- expert axis 0, fsdp axis 1

Also keep a negative check showing that a naive tuple-axis `tiled=True` gather
produces the wrong layout.

2. TPU correctness smoke

Run a tiny synthetic DeepSeek-shaped training job on the smallest available TPU
slice with both `fsdp` and `expert` greater than one, ideally:

```text
ici_fsdp_parallelism=2
ici_expert_parallelism=2
dataset_type=synthetic
steps=2-5
enable_checkpointing=false
```

Shrink model dimensions and layer count as needed. This test validates compile
and runtime layout correctness for the actual MaxText branch, not real 671B
memory or performance.

3. Focused gather microbench

Run a standalone TPU benchmark for only the changed operation:

```text
old = all_gather(expert, tiled=True, axis=<expert_axis>)
old = all_gather(fsdp, tiled=True, axis=<fsdp_axis>)

new = all_gather(("fsdp", "expert"), tiled=False, axis=0)
new = transpose + reshape
```

Use representative bf16 tensor shapes, warm up, then time repeated
`block_until_ready()` calls. Report both end-to-end time and collective-only
time if profiling can separate the communication from local layout work.

4. AOT compile old and new full-shape runs

Before allocating a large TPU slice, use `train_compile.py` to compile both the
base commit and PR commit for the target topology with identical config and XLA
flags:

```text
compile_topology=v5p-128
compile_topology_num_slices=1
compiled_trainstep_file=<old_or_new_trainstep_file>
```

The AOT compile can catch memory-planning OOMs before spending v5p-128 runtime.
The old and new commits must be compiled separately because the HLO differs.

5. v5p-128 synthetic A/B

If both AOT compiles succeed, allocate v5p-128 and run old/new synthetic jobs
using the precompiled train steps:

```text
dataset_type=synthetic
enable_checkpointing=false
compiled_trainstep_file=<old_or_new_trainstep_file>
steps=<warmup + measured>
```

Use the same run config, topology, XLA flags, batch size, sequence length, and
profiler settings. Discard warmup steps and compare steady-state step time.

## Reporting Template

Use placeholders in the PR or commit message until numbers are filled in:

```text
TPU smoke: <TPU_TOPOLOGY>, fsdp=<FSDP_PARALLELISM>, expert=<EXPERT_PARALLELISM>,
steps=<SMOKE_STEPS>.

Focused gather microbench: <MICROBENCH_TOPOLOGY>, mesh=<FSDP>x<EXPERT>,
shape(s)=<TENSOR_SHAPES>, old=<OLD_GATHER_MS>ms/call,
new=<NEW_GATHER_MS>ms/call, end-to-end speedup=<E2E_SPEEDUP_X>x,
collective speedup=<COLLECTIVE_SPEEDUP_X>x.

671B synthetic A/B: AOT-compiled old and new train steps for <COMPILE_TOPOLOGY>,
then ran <WARMUP_STEPS> warmup + <MEASURED_STEPS> measured synthetic steps on
<RUN_TOPOLOGY>; old=<OLD_STEP_MS>ms/step, new=<NEW_STEP_MS>ms/step,
speedup=<STEP_SPEEDUP_X>x.
```

## Expected Risks

- Cold compiling both variants while holding v5p-128 would likely dominate the
  experiment. Precompile first.
- v5p-128 has enough aggregate HBM to make a full-shape synthetic attempt
  plausible, but optimizer state, activations, temporary buffers, and
  fragmentation can still OOM.
- Tiny smoke tests prove branch coverage and layout correctness, not real
  speedup.

## Results So Far

### Local/Focused Correctness

- Direct equivalence testing found a real PR bug: `_fused_gather_expert1_fsdp0`
  originally assumed rank-2 tensors, but the real path also feeds rank-3 MLA
  weights such as `wq_b`/`wkv_b` with layout `P("fsdp", "expert", None)`.
- Updating that helper to preserve trailing dimensions makes the fused helper
  match the old two-gather sequence for rank-2 and rank-3 inputs.

### Focused TPU Gather Microbench

Ran on `v5p-8` with a 2x2 local mesh (`fsdp=2`, `expert=2`) using a `shard_map`
harness that binds the same named axes as the MaxText path. All cases had
`max_diff=0.0`.

```text
expert1_fsdp0_rank3_small: shape=(2, 4, 5), old=0.307ms, fused=0.290ms, speedup=1.059x
expert1_fsdp0_q_lora:      shape=(7168, 1536), old=0.632ms, fused=0.545ms, speedup=1.161x
expert1_fsdp0_rank3_mla:   shape=(1536, 128, 128), old=1.238ms, fused=0.932ms, speedup=1.328x
expert1_fsdp0_up_proj:     shape=(1536, 24576), old=1.538ms, fused=1.227ms, speedup=1.254x
expert0_fsdp2_attn_out:    shape=(128, 128, 7168), old=4.422ms, fused=3.723ms, speedup=1.188x
expert0_fsdp1_shared_wo:   shape=(2048, 7168), old=0.759ms, fused=0.633ms, speedup=1.199x
```

### AOT Status

Full `deepseek3-671b-batchsplit` AOT for `compile_topology=v5p-128` does not
currently reach the fused gather path. With `ici_fsdp_parallelism=16` and
`ici_expert_parallelism=4`, lowering fails in the dense prefix attention output
Qwix dot before batchsplit MoE:

```text
DuplicateSpecError: P(('fsdp', 'expert'), None, 'fsdp') has duplicate entries for fsdp
ShardingTypeError: dot_general ... produces an illegally sharded result:
bf16[64@(fsdp,expert),2048,7168@fsdp]
```

A MoE-only probe of the actual batchsplit config, with the dense prefix removed
and `data_sharding` aligned to the implementation's hardcoded
`fsdp_transpose` axis, still fails before `gather_weights`:

```text
in_specs P(('data', 'fsdp', 'fsdp_transpose', 'expert', 'context'), None, None)
does not match input P(('fsdp', 'expert'), None, None)
```

The `deepseek3-671b-2dfsdp` config is the useful AOT probe for this PR path,
because its attention weights are sharded over both `fsdp` and `expert` axes.
The public `deepseek3-671b-batchsplit` config does not match the fixed
`gather_weights()` attention specs: e.g. `q_lora_up_proj` is configured as
unsharded, so `wq_a` arrives as `P("fsdp", None)` while `gather_weights()`
expects `P("fsdp", "expert")`.

Local AOT work on July 6, 2026 found and fixed several stale FP8 batchsplit
issues before the fused gather path could be compiled:

- Replace hardcoded activation specs with
  `logical_to_mesh_axes(("activation_batch", None, None), ...)`, so configs
  without `fsdp_transpose` no longer fail the input `shard_map` spec.
- Call the Qwix Linen dot module via `.apply({})`.
- Pass `inputs_positions` through the current `AttentionOp.__call__` signature.
- Keep `process_activations()` routed MoE weight specs aligned with
  `gather_weights()` output specs: `P(None, None, expert)` for routed `wi` and
  `P(None, expert, None)` for routed `wo`.
- Fix `wo_gather_axes` to read `wo_pspec[2]`, the output embedding dimension,
  rather than `wo_pspec[1]`.

With those fixes, this AOT command shape compiles successfully on a CPU host for
`compile_topology=v5p-128`:

```text
model_name=deepseek3-671b-2dfsdp
use_batch_split_schedule=true
batch_split_factor=1
use_qwix_quantization=true
use_manual_quantization=false
quantization=fp8_full
base_num_decoder_layers=1
first_num_dense_layers=0
base_mlp_dim=2048
ici_fsdp_parallelism=4
ici_fsdp_transpose_parallelism=4
ici_expert_parallelism=4
max_target_length=128
wi_tile_*_batch_seq=128
wo_tile_*_batch_seq=128
wi/wo embed_dim and mlp_dim tiles=256
```

The default `*_batch_seq=512` tile setting still reaches compile but fails in
Mosaic/Qwix with:

```text
infer-vector-layout: unsupported shape cast
vector<1x512xbf16> -> vector<512x1xbf16>
```

That is consistent with upstream commentary: PR #4152 explicitly says Tokamax
GMM smoke tests used smoke train instead of AOT because AOT was blocked by an
internal bug, and PRs #3319/#3405/#3770 describe DeepSeek batchsplit Qwix as a
workaround-heavy path after the switch to pure JAX.
