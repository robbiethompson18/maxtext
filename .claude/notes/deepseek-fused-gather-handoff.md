# DeepSeek Fused Gather Handoff

Date: July 6, 2026

## Current State

Fork PR: https://github.com/robbiethompson18/maxtext/pull/1

Branch: `fuse-expert-fsdp-gather`

Latest pushed commit at handoff:

```text
eb4ae3a88 fix(deepseek_batchsplit_fp8): repair FP8 batchsplit AOT path
```

Commits on the branch:

```text
da5bc6903 perf(deepseek_batchsplit_fp8): fuse expert+fsdp weight gathers
3d0acbf75 docs: add DeepSeek fused gather validation plan
eb4ae3a88 fix(deepseek_batchsplit_fp8): repair FP8 batchsplit AOT path
```

The temporary GCE compile VM `maxtext-aot-fix-20260706` was deleted after the
AOT run. No TPU/VM resources should still be running from this investigation.

## What The PR Does

The original performance change is in `src/maxtext/models/deepseek_batchsplit_fp8.py`.
It replaces repeated sequential `all_gather(..., axis_name="expert", tiled=True)`
then `all_gather(..., axis_name="fsdp", tiled=True)` calls with a single untiled
tuple-axis gather plus local transpose/reshape code.

The fused helper is used for these weight layouts:

```text
P("fsdp", "expert")
P("fsdp", "expert", None)
P("expert", None, "fsdp")
P("expert", "fsdp")
```

The correctness constraint is subtle: the two original gather axes concatenate
into different tensor dimensions, so `tiled=True` over `("fsdp", "expert")`
would be wrong. The fused implementation gathers the two mesh axes as separate
new local dimensions, then moves/reshapes them into the same positions the old
two-call sequence produced.

## Validation Done

Local/focused correctness:

- Found and fixed a real bug in the initial fused helper: it assumed rank-2
  inputs, but real MLA weights include rank-3 tensors such as `wq_b`/`wkv_b`.
- Verified fused output matched the old two-gather sequence for all three fused
  layouts used by `gather_weights()`.

Focused TPU gather microbench:

- Ran on `v5p-8` with a 2x2 local `fsdp x expert` mesh.
- All tested cases had `max_diff=0.0`.
- Observed speedups ranged from about `1.06x` to `1.33x` on the focused gather
  harness, depending on tensor shape.

AOT compile:

- AOT compile succeeded on a CPU host for:

```text
model_name=deepseek3-671b-2dfsdp
compile_topology=v5p-128
use_batch_split_schedule=true
batch_split_factor=1
use_qwix_quantization=true
use_manual_quantization=false
quantization=fp8_full
base_num_decoder_layers=1
first_num_dense_layers=0
base_mlp_dim=2048
max_target_length=128
ici_fsdp_parallelism=4
ici_fsdp_transpose_parallelism=4
ici_expert_parallelism=4
wi_tile_*_batch_seq=128
wo_tile_*_batch_seq=128
wi/wo embed_dim and mlp_dim tiles=256
```

This is not an end-to-end TPU training run. It proves the repaired path can lower
and compile for a v5p-128 topology with a reduced synthetic shape.

## What Had To Be Fixed To Compile

The AOT work exposed stale code around the fused gather path. The final commit
fixes these surrounding issues:

- Uses `logical_to_mesh_axes(("activation_batch", None, None), ...)` instead of
  hardcoded activation specs containing `fsdp_transpose`.
- Calls the Qwix Linen dot module via `.apply({})`.
- Passes `inputs_positions` to the current `AttentionOp.__call__` signature.
- Keeps `process_activations()` routed MoE input specs aligned with
  `gather_weights()` output specs.
- Fixes `wo_gather_axes` to use `wo_pspec[2]`, the output embedding dimension,
  not `wo_pspec[1]`.

These fixes are not the fused gather optimization itself. They are path repair
needed to exercise the relevant DeepSeek FP8 batchsplit code.

## Upstream Context

Relevant public upstream PRs:

- https://github.com/AI-Hypercomputer/maxtext/pull/3319 - merged March 5, 2026.
  Explicitly passed a Qwix rule to GMM because pure-JAX DeepSeek batchsplit broke
  Qwix interception.
- https://github.com/AI-Hypercomputer/maxtext/pull/3405 - closed, not merged as
  a PR, but the author comments that a related commit was merged. It describes
  more explicit Qwix plumbing for DeepSeek batchsplit.
- https://github.com/AI-Hypercomputer/maxtext/pull/3770 - closed, not merged. It
  contains useful commentary about FP8 Megablox for batchsplit.
- https://github.com/AI-Hypercomputer/maxtext/pull/4152 - merged June 12, 2026.
  Adds Tokamax GMM smoke tests and says they used smoke train instead of AOT
  because AOT was blocked by an internal bug.

Interpretation: this is not completely abandoned code, but it is a fragile,
workaround-heavy experimental path. People have touched it recently, but
reviewers may reasonably ask why a performance PR is bundled with repairs for a
path that barely compiles.

## Why We Are Not Submitting Yet

Robbie decided not to submit this PR now. The main reason is review risk:

- The speedup target is inside a hard-to-understand JAX/shard-map/Qwix/TPU path.
- The path needed unrelated repairs just to AOT compile.
- We have focused microbench numbers and a reduced AOT compile, but not a real
  end-to-end TPU training A/B.
- Without enough JAX/SPMD fluency, defending the layout transforms and the stale
  path repairs in review would be uncomfortable.

Reasonable future path if revisiting:

1. Re-read this note and `.claude/notes/deepseek-fused-gather-validation-plan.md`.
2. Split the stale-path repairs from the fused-gather performance change if
   upstream submission is still desired.
3. Run a small TPU smoke train that actually executes the repaired FP8
   batchsplit path.
4. Run a focused gather microbench again on the exact target topology.
5. Only then decide whether to ask upstream maintainers if this path is worth
   optimizing.
