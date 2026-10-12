# Optimization 1 — SegmentBroadcast: when a cheap forward hides an expensive backward

Grouped GEMM did everything it was supposed to do. It cut kernel launches per
step from 2394 to 1515, collapsed 234 NCCL all-reduces into 94, and drove GPU
utilisation from 55% to 96%. And it made training **6% slower**.

This is the report of why, how we found it, and the eleven-line
`torch.autograd.Function` that turned a 1.06x regression into a 1.83x speedup.

| | sequential loop | grouped GEMM | grouped GEMM + SegmentBroadcast |
| --- | --- | --- | --- |
| step-to-step period (profiled) | 203.43 ms | 215.71 ms | **111.28 ms** |
| GPU busy per step | 110.97 ms | 207.66 ms | **107.43 ms** |
| GPU utilisation | 54.6% | 96.3% | 96.5% |
| kernels launched per step | 2394 | 1515 | 1467 |
| throughput (unprofiled) | 476k tok/s | 283k tok/s | **586k tok/s** |

---

## Contents

1. [The setup](#1-the-setup)
2. [The regression: grouped GEMM made the step slower](#2-the-regression-grouped-gemm-made-the-step-slower)
3. [Finding it](#3-finding-it)
4. [The fix: SegmentBroadcast](#4-the-fix-segmentbroadcast)
5. [How the numbers changed](#5-how-the-numbers-changed)
6. [What this generalises to](#6-what-this-generalises-to)

---

## 1. The setup

Four H100s, `TP=2` with sequence parallelism, so `DP=2`. Eight experts, top-2
routing, four layers, `d_model=512`, `d_ff=1024`. Batch 128 × sequence 256,
which is **65536 tokens per step globally** and — after top-2 routing and the
all-gather dispatcher — tens of thousands of rows entering the expert bank on
every rank.

```bash
nsys profile -o "$NSYS_DIR/<tag>" --force-overwrite=true \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -t cuda,nvtx,cudnn,cublas -s none \
  python -m torch.distributed.run --standalone --nproc-per-node 4 \
    -m train.train \
    --tensor-model-parallel-size 2 --sequence-parallel \
    --num-moe-experts 8 --moe-router-topk 2 --dropout 0.0 \
    --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
    --num-steps 8 --batch-size 128 --seq-len 256 \
    [--moe-grouped-gemm] \
    --profile-start-step 3 --profile-stop-step 6 --profile-ranks 0
```

Three profiles, all capturing steps 3–6 so startup, autotuning and the NCCL
rendezvous stay out of the picture:

| profile | expert path |
| --- | --- |
| `steps_3_to_6_fix_sync_no_grouped_gemm` | `Experts` — Python loop over 8 MLPs |
| `steps_3_to_6_fix_sync_grouped_gemm` | `GroupedExperts` — two `grouped_mm` calls |
| `steps_3_to_6_grouped_gemm_segbias` | `GroupedExperts` + `SegmentBroadcast` |

Reports were exported with `nsys export --type sqlite` and analysed with scripts
in `runs/ch6-interactive/analysis/gg/`. Every number below is from rank 0.

### Context: the expert math was never the problem

Worth establishing up front, because it reframes everything that follows. Adding
up *every* matmul kernel in the model — attention, the MLP, the lm-head, the
experts:

| | matmul time | matmul calls | distinct GEMM kernel variants |
| --- | --- | --- | --- |
| sequential | 4.37 ms/step | 276 | **136** |
| grouped GEMM | 4.63 ms/step | 108 | 14 |

About **4 ms of actual matrix multiplication in a 203 ms step**. This model is
far too small for the GPU; the entire exercise is a fight against overhead.

The 136-vs-14 column is the clearest single picture of what the Python loop
does. Each expert gets a different number of tokens, so cuBLAS re-picks a tile
configuration for every expert in every layer in every direction — 136 different
`nvjet_sm90_*` variants, each launched a handful of times, each too small to
fill the machine. Grouped GEMM asks for one jagged batched GEMM instead and gets
14 variants, of which the main one is a single `device_kernel` launched 24 times
per step (4 layers × 2 forward + 4 backward grouped GEMMs) for a total of
2.43 ms.

---

## 2. The regression: grouped GEMM made the step slower

### What it was supposed to do, and did

Every mechanical goal was met. Per step, on rank 0:

- **Kernel launches: 2394 → 1515.** The per-expert Python dispatch is gone.
- **NCCL all-reduces: 234 → 94**, costing 16.69 ms → 5.51 ms. Two effects
  stack here. `RowParallelLinear` used to post one all-reduce per expert; the
  bank now reduces once. And stacking the weights collapses 32 parameter
  tensors per layer into 4, so `sync_gradients` has 112 fewer tensors to
  all-reduce.
- **No device→host sync.** `tokens_per_expert.tolist()` is gone; `offs` is
  computed and consumed on-device.
- **GPU utilisation: 54.6% → 96.3%.**

That last line is the one that misleads. Utilisation is a ratio, and it can rise
because the numerator grew just as easily as because the denominator shrank.

### What actually happened

```
                                    sequential    grouped GEMM
step-to-step period                  203.43 ms       215.71 ms      1.06x SLOWER
GPU busy per step                    110.97 ms       207.66 ms      1.87x MORE WORK
```

The GPU went from idle 45% of the time to busy 96% of the time by being given
**nearly twice as much work to do**. The step got longer.

### Why it looked like a 2.6x win

The number most people read off an Nsight timeline — the width of the
`train-step N` NVTX range — said the opposite:

```
mean NVTX `train-step` range width:   187.44 ms  ->  71.96 ms      2.60x "faster"
```

An NVTX range measures **CPU time**: how long the Python loop body took to
*queue* the step. Kernel launches are asynchronous, so when you remove CPU
overhead the interpreter simply reaches the end of the loop body sooner. It does
not mean the work finished sooner. It means the CPU got further ahead of the GPU
before something forced it to wait.

And here is the trap that makes this specific case so deceptive — the thing that
forced it to wait was **outside the NVTX range**:

```306:310:train/trainer.py
            capture.step_end(step)

            aux_losses = collect_aux_losses_for_logging()
            if aux_losses:
                running_aux += torch.stack(aux_losses).mean().item()
```

The trainer deliberately keeps logging outside the `train-step` range, with a
comment saying this is "to keep the step width honest". In the CPU-bound regime
that was true. In the GPU-bound regime it is exactly backwards: `.item()` is a
blocking sync, and all the queue-drain time migrated into untraced territory.

Measured per step, time spent *between* consecutive `train-step` ranges:

| | sequential | grouped GEMM |
| --- | --- | --- |
| outside the ranges | 9.54 ms | **143.12 ms** |
| of which `cudaStreamSynchronize` | 9.15 ms | 142.45 ms |

60% of the grouped-GEMM run's wall time was in a gap the NVTX ranges never
covered. The optimisation did not make the step faster; it moved the waiting
somewhere the instrument could not see.

---

## 3. Finding it

### 3.1 Pick a clock that cannot lie

There are three candidate measurements of "how long is a step", and only one of
them survives contact with an async runtime.

**(a) NVTX range width.** CPU-side only. Already shown to be wrong by 2.6x in
exactly the direction that flatters the change you are evaluating. Never use it
alone.

**(b) Capture window ÷ number of steps.** Tempting, because `CaptureRange` does
`torch.cuda.synchronize()` and `dist.barrier()` on both edges, so the window
boundaries really are sharp. But the window *closes* when the last `train-step`
range closes, and the closing sync happens after that. About 140 ms of
grouped-GEMM GPU work executed after the window ended. This method reported
179.30 ms against a true 215.71 ms — biased low, and biased low by more for the
run that is further behind.

**(c) Step-to-step period.** Start of `train-step N` to start of
`train-step N+1`. Self-consistent, includes every drain and every gap by
construction, and needs no assumptions about where syncs live. This is the one
to use.

```
                       step 3->4   step 4->5   step 5->6      mean
sequential              220.71      207.19      182.41      203.43 ms
grouped GEMM            214.88      215.65      216.59      215.71 ms
```

The *shape* is informative too. Grouped GEMM's periods vary by 1.7 ms —
metronomic, the signature of a GPU-bound run where the CPU always arrives early.
Sequential's vary by 38 ms, because the CPU is pacing the step and every
scheduling hiccup shows up.

In the Nsight GUI this means dragging a measurement from the **left edge of one
`train-step` row to the left edge of the next**, not across a single range.

### 3.2 Two methodology traps that corrupt a 4-rank report

Before trusting any aggregate, two things in these reports had to be sorted out.
Both would have silently produced plausible-looking wrong answers.

**`--profile-ranks 0` does not restrict the report.** All four ranks appeared in
both profiles with full NVTX and CUDA data. Nsight's
`--capture-range=cudaProfilerApi` is a **session-wide** switch, not a per-process
one: when rank 0 calls `cudaProfilerStart`, collection turns on for every process
nsys is tracing, including the three that never call it.

That left the non-triggering ranks with a corrupted window. `step_begin`
barriers, *then* rank 0 flips the profiler — so ranks 1–3 pushed their
`train-step 3` marker microseconds before collection was live, and that push was
never recorded. Their timelines came out shifted by a step, plus a truncated
`train-step 7` at the far end whose timestamps were in the raw clock domain
(`start=2377740574740944`, about 27 days) instead of session-relative. In the
sequential report those phantom ranges even had *negative* durations.

```
rank 0:  train-step 3, 4, 5, 6          <- what was asked for
rank 1:  train-step 4, 5, 6, 7(garbage)
rank 2:  train-step 4, 5, 6, 7(garbage)
rank 3:  train-step 4, 5, 6, 7(garbage)
```

This is the entire explanation for "the ranks report different step times". They
did not disagree; three of them were measuring the wrong steps.

[`train/profiling.py`](train/profiling.py) now adds a second barrier *after* the
profiler toggle, plus a short settle, because nsys flips collection per-process
and not instantly — a barrier alone still left one rank short. All four ranks now
report `train-step 3, 4, 5, 6` with no phantom range.

**`correlationId` is only unique within a process.** The natural way to attribute
a kernel to the code that launched it is to join
`CUPTI_ACTIVITY_KIND_KERNEL.correlationId` to
`CUPTI_ACTIVITY_KIND_RUNTIME.correlationId` and then find the enclosing NVTX
range on that thread. Across a 4-rank report that silently mis-attributes about
a quarter of all kernels:

```
sequential report:  22112 of 85787 correlation ids are used by more than one rank
grouped report:     12979 of 48794
```

Rank *r* drives device *r*, so GPU work was attributed by `deviceId` instead,
which is collision-free.

### 3.3 Where the time went

With an honest clock and correct attribution, the question becomes: the GPU is
doing 97 ms/step more work than before — doing *what*?

Diffing GPU time per kernel over matched three-period windows:

```
kernel                                     seq ms     gg ms   delta    seq n    gg n
-----------------------------------------------------------------------------------
ncclDevKernel_AllReduce_Sum_f32             16.69      5.51  -11.17    234.0    94.0
vectorized_elementwise_kernel               16.98     12.33   -4.65    732.0   404.0
reduce_kernel                                2.11      0.95   -1.16    102.0    38.0
elementwise_kernel                          10.50      9.88   -0.62    250.0   218.0
memcpy                                       0.52      0.05   -0.47     60.0    24.0
device_kernel (the grouped GEMMs)            0.00      2.46   +2.46      0.0    24.0
indexing_backward_kernel                     0.00    114.27 +114.27      0.0     8.0
-----------------------------------------------------------------------------------
TOTAL                                      110.98    207.66  +96.68
```

Every line except one is a win. `indexing_backward_kernel` runs **8 times per
step for 114.27 ms — 55% of all GPU time** — and does not exist at all in the
sequential run.

Eight calls per step is 4 layers × 2, which points straight at a pair of lines.
Advanced indexing in the MoE path comes from three places; the dispatcher's
`index_select` and `scatter_add_` in
[`model/moe/moe_utils.py`](model/moe/moe_utils.py) are identical in both runs, so
the only new ones were the two bias gathers added by the grouped-GEMM
implementation itself:

```python
h = h + self.fc1_bias.to(dtype)[row_expert]        # once per layer
out = out + self.fc2_bias.to(out.dtype)[row_expert] # once per layer
```

Confirmation came from the gap analysis in §2: of the 429 ms spent in
inter-range gaps across the capture, 342.81 ms of GPU time was
`indexing_backward_kernel` across 24 launches. Those kernels were *launched*
inside the backward pass but *executed* in the gap, because the GPU was running
a full step behind the CPU.

### 3.4 Confirming it in isolation

A profile tells you what correlates. A microbenchmark tells you what causes.
Reproducing just the gather at the profile's shapes — `(8, 512)` bias broadcast
to `(32768, 512)` in bf16, 4096 duplicate rows per expert:

```
  bias[row_expert]           fwd  0.039 ms   bwd  4.218 ms
  index_select               fwd  0.034 ms   bwd  0.410 ms
  repeat_interleave          fwd  0.053 ms   bwd  0.408 ms
  SegmentBroadcast           fwd  0.040 ms   bwd  0.580 ms
```

The forward is free. The backward is 100x the forward, and it scales *worse than
linearly* in the thing that was just increased sixteen-fold — the batch size:

```
  rows=4096    indexing   0.380 ms   segment  0.097 ms  ( 3.9x)
  rows=8192    indexing   0.698 ms   segment  0.132 ms  ( 5.3x)
  rows=16384   indexing   1.866 ms   segment  0.320 ms  ( 5.8x)
  rows=32768   indexing   4.222 ms   segment  0.586 ms  ( 7.2x)
  rows=65536   indexing   8.369 ms   segment  1.080 ms  ( 7.7x)
```

This is why the bug hid for so long. At the batch size the grouped GEMM was
originally validated on, the gather backward cost a fraction of a millisecond
and the change looked like a clean ~1.8x win. The regression only appeared when
the batch grew.

---

## 4. The fix: SegmentBroadcast

### 4.1 Why `indexing_backward_kernel` is slow

`bias[row_expert]` reads row `row_expert[i]` of an `(8, 512)` tensor for each of
65536 output rows. Running that in reverse means accumulating 65536 incoming
gradient rows back into 8 slots — so roughly **8192 rows land on every single
output slot**.

PyTorch handles duplicate-heavy accumulating scatters with a general-purpose
kernel that sorts the indices and then does a segmented reduction. That is a
reasonable design for an arbitrary index tensor. Here it runs at roughly 3 GB/s
effective bandwidth on an H100 — about 14 ms to read a 33 MB tensor once.

### 4.2 Why we can do better

`row_expert` is not arbitrary. The token dispatcher permuted the tokens into
expert order before they ever reached the experts, so `row_expert` is
**non-decreasing**: expert 0 owns one contiguous run of rows, then expert 1, and
so on. The run boundaries are already sitting in `offs`, the same cumulative
count tensor the grouped GEMM uses for its group boundaries.

```
tokens_per_expert   [  3,   3,   2]
offs (cumulative)   [  3,   6,   8]
row_expert           0  0  0  1  1  1  2  2       <- sorted, by construction
                    \_______/\_______/\____/
                     expert0  expert1  expert2
```

Forward is a **segment broadcast**. Backward is a **segment sum**: one linear
pass over the gradient, no sorting, no atomic contention, each row read exactly
once. Autograd cannot infer this from a gather — it has to be told.

### 4.3 The code

```57:103:model/moe/experts.py
class _SegmentBroadcast(torch.autograd.Function):
    """``bias[row_expert]`` where ``row_expert`` is known to be non-decreasing.
    ...
    """

    @staticmethod
    def forward(ctx, bias, row_expert, offs):
        ctx.save_for_backward(row_expert, offs)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, row_expert)

    @staticmethod
    def backward(ctx, grad_out):
        row_expert, offs = ctx.saved_tensors
        grad = grad_out.contiguous().float()
        if _segment_reduce is not None:
            bounds = torch.cat([offs.new_zeros(1), offs]).to(torch.int64)
            summed = _segment_reduce(
                grad, "sum", offsets=bounds, axis=0, initial=0, unsafe=True
            )
        else:
            summed = grad.new_zeros(ctx.num_experts, grad.shape[-1])
            summed.index_add_(0, row_expert, grad)
        return summed.to(grad_out.dtype), None, None
```

and the two call sites become:

```python
h = h + _SegmentBroadcast.apply(self.fc1_bias.to(dtype), row_expert, offs)
...
out = out + _SegmentBroadcast.apply(self.fc2_bias.to(out.dtype), row_expert, offs)
```

The forward is unchanged in substance — `index_select` instead of `[]`, same
result, same cost. All the value is in replacing the inferred backward.

### 4.4 Four details that decide whether it works

**`offs` needs a leading zero and int64.** `segment_reduce` wants
`num_experts + 1` boundaries describing `[start, end)` of each segment, while
`offs` holds cumulative *ends* only. Hence
`torch.cat([offs.new_zeros(1), offs]).to(torch.int64)`.

**`initial=0` handles the empty segment.** An expert that received no tokens has
a zero-length segment. Without an explicit initial value a sum over nothing is
not well defined and you get an identity element you did not choose — or a NaN
that will quietly poison the optimizer three steps later. With `initial=0` it
produces exact zeros. `tools/check_grouped_experts.py` deliberately gives expert
0 zero tokens and expert 1 three tokens for precisely this reason, and now
asserts zero gradient for the weight *and* both biases.

**`unsafe=True` is not an optimisation, it is load-bearing.** The default path
validates that the offsets are monotonic and in range, which requires reading
them — a device-to-host copy, once per call, 8 times per step. That single sync
would have given back the entire win. We generate `offs` ourselves from a
`cumsum`, so the invariant holds by construction.

**fp32 accumulation is free and fixes a real bug.** `grad_out` is bf16 and we are
summing ~8192 of them per slot. The three bf16-accumulating variants disagreed
with each other by about 20%, which looked like harmless rounding noise until
checked against an fp64 segment sum of the same data:

```
fp64 reference: max|grad| = 202.2385
  bias[row_expert]           max abs err  36.96   rel 1.83e-01
  index_select               max abs err  38.86   rel 1.92e-01
  repeat_interleave          max abs err  28.31   rel 1.40e-01
  SegmentBroadcast           max abs err   0.50   rel 2.47e-03
```

The original code's bias gradient was **18% wrong**. Repeating the experiment in
fp32 gives `1.5e-07` for every variant, confirming the spread was purely the
accumulation dtype and not a bug in any one of them. Casting to `.float()` before
the reduction makes `SegmentBroadcast` 74x more accurate than what it replaced,
at no measurable cost.

### 4.5 Alternatives considered

**`index_select` alone** is a one-line change and 10x faster in the backward
(0.410 ms vs 4.218 ms) because `index_add_` does not sort. Rejected: it keeps
bf16 atomic accumulation, so the gradient stays ~19% off.

**`repeat_interleave(bias, counts, dim=0)`** performs identically to
`index_select` and reads more naturally, but has the same accuracy problem and
additionally needs `counts` rather than `offs`.

**Folding the bias into the GEMM** — append a ones-column to the activations and
a bias row to the weights — eliminates the gather entirely and is the textbook
answer. Rejected here on arithmetic: `grouped_mm` requires `K` to be 8-aligned,
so 512 would pad to 520, and building the augmented activation means
materialising a ~70 MB copy every layer to save about 1 ms.

A fallback to `index_add_` is retained for environments without
`torch.segment_reduce`; it keeps the fp32 accumulation and gives up only the
sort-free access pattern.

---

## 5. How the numbers changed

### 5.1 Profile, rank 0, steps 3–6

| metric | sequential | grouped GEMM | + SegmentBroadcast |
| --- | --- | --- | --- |
| mean NVTX `train-step` width | 187.44 ms | 71.96 ms | 66.53 ms |
| **step-to-step period** | **203.43 ms** | **215.71 ms** | **111.28 ms** |
| GPU busy per step | 110.97 ms | 207.66 ms | 107.43 ms |
| GPU utilisation | 54.6% | 96.3% | 96.5% |
| kernels launched per step | 2394 | 1515 | 1467 |
| time outside `train-step` ranges | 9.54 ms | 143.12 ms | 44.34 ms |
| of which `cudaStreamSynchronize` | 9.15 ms | 142.45 ms | 44.03 ms |

**1.83x faster than the sequential loop, 1.94x faster than grouped GEMM alone.**

Note the NVTX width column one last time. It reads 187 → 72 → 67: by that
measure the fix was worth 7%, while it was actually worth 94%. The width tracks
CPU queuing, and the fix changed nothing on the CPU.

### 5.2 Kernel-level, GPU time per step

```
kernel                                        seq      grouped    + SegBroadcast
-------------------------------------------------------------------------------
indexing_backward_kernel                     0.00       114.27            0.00
segment_reduce_forward_kernel                0.00         0.00           15.10
Kernel2 (attention)                         21.02        20.96           20.84
vectorized_elementwise_kernel               16.98        12.33           12.28
ncclDevKernel_AllReduce_Sum_f32             16.69         5.51            3.44
elementwise_kernel                          10.50         9.88            9.88
ncclDevKernel_AllGather_RING_LL              8.35         8.39            8.86
unrolled_elementwise_kernel                  7.64         7.86            8.30
CatArrayBatchedCopy_alignedK_contig          4.47         4.47            4.64
cunn_SoftMaxBackward                         4.35         4.35            4.34
cunn_SoftMaxForward                          2.82         2.82            2.82
device_kernel (the grouped GEMMs)            0.00         2.46            2.43
reduce_kernel                                2.11         0.95            0.95
multi_tensor_apply_kernel                    1.90         1.90            1.89
-------------------------------------------------------------------------------
TOTAL                                      110.98       207.66          107.43
```

`indexing_backward_kernel` is gone. `segment_reduce_forward_kernel` replaces it
at **15.10 ms for the same 8 calls per step** — a 7.6x reduction, matching the
7.7x the microbenchmark predicted at 65536 rows.

The rest of the column is the grouped-GEMM win that was always there, now
visible: NCCL all-reduce 16.69 → 3.44 ms, `vectorized_elementwise` 16.98 → 12.28,
`reduce_kernel` 2.11 → 0.95. Attention (`Kernel2`, 21 ms) and the softmaxes are
untouched, as they should be — nothing in this change touches them.

### 5.3 Correctness

`tools/check_grouped_experts.py` at TP=2 with 65536 rows, against an fp32
sequential reference:

```
tokens per expert: [0, 3, 12946, 4811, 15954, 15898, 5633, 10291]

=== error vs the fp32 sequential reference (bf16 autocast) ===
quantity                  sequential       grouped
output                      4.76e-03      5.26e-03   [ok]
d(input)                    4.26e-03      4.26e-03   [ok]
d(fc1_weight)               5.79e-03      5.33e-03   [ok]
d(fc1_bias)                 4.79e-03      5.12e-03   [ok]
d(fc2_bias)                 0.00e+00      3.37e-06   [ok]

zero-token expert 0 weight-grad   max = 0.000e+00 [ok]
zero-token expert 0 fc1-bias-grad max = 0.000e+00 [ok]
zero-token expert 0 fc2-bias-grad max = 0.000e+00 [ok]

  sequential loop :    4.75 ms
  grouped GEMM    :    0.85 ms   (5.60x faster)
```

The two bias rows and the two bias zero-token assertions were added as part of
this work. The checker previously verified the output, the input gradient and
the `fc1` weight gradient — none of which the bias path touches. A change can
only be trusted to the extent that something tests the thing it changed.

### 5.4 End to end, without the profiler

Sixteen steps at batch 128, steady state measured over steps 8–16:

| step | sequential | grouped GEMM | + SegmentBroadcast |
| --- | --- | --- | --- |
| 4 | 11.0009 | 11.0008 | 11.0008 |
| 8 | 10.8044 | 10.8043 | 10.8044 |
| 12 | 10.4968 | 10.4966 | 10.4967 |
| 16 | 10.1951 | 10.1951 | 10.1951 |
| **throughput** | **476k tok/s** | **283k tok/s** | **586k tok/s** |
| **step time** | **138 ms** | **232 ms** | **112 ms** |

Loss curves agree to four decimal places across all three, which is what makes
this a pure performance change. And the unprofiled numbers confirm the severity:
`--moe-grouped-gemm` had been a **1.7x regression**, not a small one.

### 5.5 A caveat on profiler overhead

Comparing profiled step times against unprofiled ones exposes something worth
carrying forward:

| | profiled | unprofiled | nsys overhead |
| --- | --- | --- | --- |
| sequential | 203.43 ms | 138 ms | **+48%** |
| grouped + SegmentBroadcast | 111.28 ms | 112 ms | **~0%** |

Nsight's cost is per-launch CPU work. A CPU-bound run pays it in full; a
GPU-bound run absorbs it in slack it already had. So the profiler systematically
flatters any optimisation that reduces launch count: the same change reads as
1.83x under nsys and 1.23x without it.

Both numbers are real, and neither is the one to quote. Use the profile to find
out *where* time goes; use an unprofiled run to find out *how much* you saved.

---

## 6. What this generalises to

**A cheap forward can hide an expensive backward.** `bias[row_expert]` costs
0.04 ms forward and 4.2 ms backward. Nothing about reading the forward code
suggests it, and no NVTX range will show it, because the launch is cheap either
way and the kernel executes long after the range that launched it has closed.

**Rising GPU utilisation is not evidence of a speedup.** It is a ratio. It went
up here because the numerator nearly doubled. Always pair it with an absolute
time.

**An NVTX range measures CPU time.** In an async runtime it tells you how fast
you queued work, not how fast it ran. The moment you optimise the CPU side, the
range narrows and the waiting relocates — frequently to code outside the range,
which makes the instrument look *better* precisely when it has become least
informative. Measure step-to-step periods.

**When autograd derives a backward, it derives a general one.** It knew
`row_expert` was an index tensor; it could not know the index was sorted. Any
time you hold a structural invariant the framework cannot see — sorted indices,
contiguous segments, disjoint writes — there may be an order of magnitude in
telling it so.

**Test what you changed.** The checker was thorough about the GEMMs and silent
about the bias, which is the only thing the implementation hand-rolled, and so
the only thing that was wrong.

### Next

`segment_reduce_forward_kernel` is now the second-largest kernel in the step at
15.10 ms, and `grad-sync` still posts 94 latency-bound collectives per step that
do not shrink with batch size. Both are larger than the 2.43 ms the expert math
actually costs.

> Picked up in
> [**Optimization 2 — a Triton kernel for the segment sum**](optimization2-TritonKernelSegmentBroadcast.md):
> `segment_reduce` turned out to be 96x off the memory-bandwidth floor because
> it parallelises over the 4096 output elements rather than the 65536 rows. Two
> Triton kernels took it from 14.82 ms a step to 0.32 ms, and the step from
> 110 ms to 95 ms.
