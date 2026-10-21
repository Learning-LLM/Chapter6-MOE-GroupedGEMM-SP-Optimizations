# Optimization 3 — Gradient sync: 90 collectives into 2, and when that buys nothing

[Optimization 1](optimization1-SegmentBroadcast.md) closed by noting that
`grad-sync` "still posts 94 latency-bound collectives per step that do not
shrink with batch size". Ninety of those 94 are the gradient sync itself. This
is the report of fixing them. The first stage is five lines, collapses the 90
into 2, and removes 159 kernel launches a step.

It is also worth **+7.2% at batch 8 and nothing at all at batch 128**, and the
reason why is the most useful thing in this document. The optimisation removes
*CPU* time. Whether that turns into throughput depends entirely on whether the
CPU was the thing you were waiting for.

| | serial | coalesced |
| --- | --- | --- |
| NCCL collectives in `grad-sync`, per step | 90 | **2** |
| `grad-sync` CPU time, per step | 4.11 ms | **0.83 ms** |
| NCCL GPU time inside `grad-sync` | 1.51 ms | 1.92 ms |
| kernels launched per step | 1439 | **1280** |
| step-to-step period (profiled) | 99.69 ms | 95.22 ms |
| throughput, batch 8 (unprofiled) | 144.7k tok/s | **155.2k tok/s** |
| throughput, batch 128 (unprofiled) | 701.7k tok/s | 700.6k tok/s |

[Stage 2](#7-stage-2--flat-buckets) then flattens those 90 small buffers into 6
contiguous ones, which halves the sync again — 1.03 ms to 0.64 ms — at the cost
of a second copy of every gradient. [Stage 3](#8-stage-3--gradients-that-live-in-the-buckets)
gives that copy back by making the bucket the place autograd writes in the first
place, taking the sync to 0.39 ms at `serial`'s memory footprint.
[Stage 4](#9-stage-4--overlapping-the-sync-with-backward) stops making the
collectives cheaper and starts moving them instead, firing each bucket from an
autograd hook mid-backward so that **48% of the data-parallel traffic happens
while the GPU is still computing gradients**.

[Stage 6](#10-stage-6--the-last-serial-loop) folds the one remaining
per-parameter loop — the sequence-parallel TP sum — into the buckets, and
[stage 7](#11-stage-7--clipping-and-the-optimizer) applies the same flat-buffer
thinking to gradient clipping and switches AdamW to its fused kernel. Stage 7 is
where the largest single throughput win in the document turns up, and it is not
in the gradient sync at all.

This document is written in stages. Stages 1 through 4 and 6 through 7 are done
and measured below. Stage 5 was skipped, for the reason in
[section 9.5](#95-stage-5-skipped).

---

## Contents

1. [The problem: one all-reduce per parameter](#1-the-problem-one-all-reduce-per-parameter)
2. [Two costs that need two different fixes](#2-two-costs-that-need-two-different-fixes)
3. [The plan: seven stages](#3-the-plan-seven-stages)
4. [Stage 0 — a dispatcher and an equivalence harness](#4-stage-0--a-dispatcher-and-an-equivalence-harness)
5. [Stage 1 — coalesced launches](#5-stage-1--coalesced-launches)
6. [How the numbers changed](#6-how-the-numbers-changed)
7. [Stage 2 — flat buckets](#7-stage-2--flat-buckets)
8. [Stage 3 — gradients that live in the buckets](#8-stage-3--gradients-that-live-in-the-buckets)
9. [Stage 4 — overlapping the sync with backward](#9-stage-4--overlapping-the-sync-with-backward)
10. [Stage 6 — the last serial loop](#10-stage-6--the-last-serial-loop)
11. [Stage 7 — clipping and the optimizer](#11-stage-7--clipping-and-the-optimizer)
12. [What this generalises to](#12-what-this-generalises-to)

---

## 1. The problem: one all-reduce per parameter

After backward, every data-parallel replica holds a different gradient — it saw
different tokens — and they have to be averaged before the optimizer runs. The
straightforward way to do that is a loop:

```209:234:train/distributed.py
def _sync_gradients_serial(model: torch.nn.Module, **_options) -> None:
    """One all-reduce per gradient tensor — the reference implementation.
    ...
    """
    dp_group = _data_parallel_group()
    dp_size = get_data_parallel_world_size()

    for param in model.parameters():
        if param.grad is None:
            continue
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=dp_group)
        param.grad.div_(dp_size)

    if mpu.sequence_parallel_is_enabled():
        tp_group = mpu.get_tensor_model_parallel_group()
        for param in model.parameters_for_sequence_parallel_allreduce():
            if param.grad is None:
                continue
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=tp_group)
```

On this model — 4 layers, `d_model=512`, 8 experts with grouped GEMM, TP=2 with
sequence parallelism — that loop issues exactly **90 collectives per step**:

| | count | why |
| --- | --- | --- |
| DP all-reduce | 72 | one per parameter tensor on the rank |
| TP all-reduce | 18 | the replicated LayerNorms: 4 layers × 2 norms × (weight, bias), plus the final norm's two |
| **total** | **90** | plus 72 `div_` launches for the averaging |

The second loop exists because of sequence parallelism. A `SequenceParallelLayerNorm`'s
weight is *replicated* across the TP group, but each TP rank only sees its shard
of the sequence, so each computes a partial gradient that has to be summed
across TP as well as averaged across DP. Sharded weights do not need this; they
are genuinely different parameters on each rank.

The problem is not the arithmetic. It is that 90 is a large number of
collectives to issue one at a time.

## 2. Two costs that need two different fixes

It is worth separating these, because almost every confusion about gradient
sync comes from conflating them, and because each stage below attacks exactly
one of them.

**Cost A — per-collective fixed overhead.** Each `dist.all_reduce` is its own
NCCL operation: a Python call, a CUDA launch, and NCCL's own setup. That floor
is tens of microseconds and it is *flat in message size*. Most of this model's
gradients are tiny — a LayerNorm weight is 512 floats, 2 KB — so reducing one
costs about what reducing a hundred of them would. The measured median
collective in `grad-sync` is **5.4 µs of GPU time**, which is pure overhead: at
NVLink bandwidth 2 KB should take nanoseconds. Summed over 90 tensors you are
paying for the launches, not for the data.

**Cost B — the whole thing is exposed.** The `grad-sync` NVTX range sits between
`backward` and `optimizer`. Nothing overlaps it. Even a perfectly efficient set
of collectives would still be a gap in which the GPU does no arithmetic.

```367:375:train/trainer.py
                    with nvtx_range("backward"):
                        loss.backward()
                    with nvtx_range("grad-sync"):
                        sync_gradients(
                            model,
                            impl=args.grad_sync_impl,
                            bucket_size_mb=args.grad_bucket_size_mb,
                        )
                    with nvtx_range("optimizer"):
```

Coalescing the launches fixes A and leaves B untouched. Flattening into
contiguous buckets fixes A more thoroughly, because one large message actually
uses the wire. Firing those buckets from autograd hooks during backward is the
only thing that fixes B, and it is what `torch.nn.parallel.DistributedDataParallel`
does internally. None of the three is a substitute for the others.

## 3. The plan: seven stages

Each stage adds **one new value to `--grad-sync-impl`** and leaves every earlier
implementation intact. That is what makes the sequence safe: `serial` never
changes, so it stays available as the reference, and any two implementations can
be compared inside a single process launch rather than across two runs.

| stage | adds | attacks | status |
| --- | --- | --- | --- |
| 0 | `--grad-sync-impl` dispatch + `tools/check_grad_sync.py` | nothing (enabler) | **done** |
| 1 | `coalesced` | Cost A: launch overhead | **done** |
| 2 | `bucketed` — flat buffers, copy in and out | Cost A: small-message bandwidth | **done** |
| 3 | `bucketed-views` — gradients as views into the buckets | the copies introduced by stage 2 | **done** |
| 4 | `overlapped` — post-accumulate-grad hooks, non-pipeline only | Cost B: exposure | **done** |
| 5 | micro-batch gating | pipeline-schedule support | **skipped** |
| 6 | `fused` — SP/TP reduce folded into the buckets | the leftover serial loop | **done** |
| 7 | flat-buffer `clip_grad_norm_`, fused optimizer | whatever is the next bubble | **done** |

Stages 1, 2 and 7 are the wins — stage 4 is a win on the profile that does not
survive a throughput measurement at this model size, which
[section 12](#12-what-this-generalises-to) is largely about. Stages 0, 3 and 6
are what make them safe, though stage 3 turns out to be a precondition for stage
4 rather than only a safety measure, for the reason in
[section 8.7](#87-why-this-stage-exists).

## 4. Stage 0 — a dispatcher and an equivalence harness

Every stage after this one changes the order in which floating-point
contributions are summed, so the first thing built was the thing that can tell a
reordering from a bug.

`sync_gradients` became a dispatcher over a registry, derived from the dict
rather than written out twice so the CLI choices and the dispatch cannot drift
apart:

```846:854:train/distributed.py
_GRAD_SYNC_IMPLS = {
    "serial": _sync_gradients_serial,
    "coalesced": _sync_gradients_coalesced,
    "bucketed": _sync_gradients_bucketed,
    "bucketed-views": _sync_gradients_bucketed_views,
    "overlapped": _sync_gradients_overlapped,
    "fused": _sync_gradients_fused,
}
GRAD_SYNC_IMPLS = tuple(_GRAD_SYNC_IMPLS)
```

`tools/check_grad_sync.py` then runs **one** forward/backward, snapshots the
pre-sync gradients, and replays that same snapshot through each implementation:

```141:147:tools/check_grad_sync.py
def restore_grads(
    model: torch.nn.Module, saved: Grads, buckets: GradientBuckets | None = None
) -> None:
    """Put the snapshotted gradients back exactly as backward left them.

    Clones on the way in as well as out: the impls all reduce in place, so
    handing them the snapshot itself would corrupt it for the next replay.
```

The replay is the whole design. Comparing two separate training runs would not
work here: the router's token distribution shifts between runs, and the
resulting gradient differences are orders of magnitude larger than the
reduction-order effects being measured. Replaying bit-identical input makes any
difference in the output attributable to the implementation.

Three details that earned their place:

**A `serial (replay)` self-test row**, held to a budget of exactly zero. It is
the same code on the same input, so a nonzero number there means the
snapshot/restore machinery is broken and no other row in the table can be
trusted.

**Errors reduced with `MAX` across all ranks** before printing. Rank 0 does the
printing, but a mis-reduced tensor-parallel shard is easily wrong on exactly one
rank.

**A count of parameters that received no gradient.** This is a precondition for
stage 4 rather than a correctness check for stage 1: a bucket that fires when a
per-parameter counter drains will wait forever on a parameter that never gets a
gradient, and a wait that never ends is a cross-rank hang rather than an error
anyone can read. On every configuration tried, all parameters get gradients —
now a checked fact rather than an assumption.

## 5. Stage 1 — coalesced launches

### 5.1 The code

```325:330:train/distributed.py
    grads = [param.grad for param in model.parameters() if param.grad is not None]
    if grads:
        with coalescing_manager(group=dp_group, async_ops=False):
            for grad in grads:
                dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=dp_group)
        torch._foreach_div_(grads, dp_size)
```

`dist._coalescing_manager` does not execute the all-reduces inline. It records
each one into a per-group op list, and on exit hands the whole list to
`ProcessGroupNCCL::allreduce_coalesced`, which wraps them in a single
`ncclGroupStart`/`ncclGroupEnd`. One launch, one set of handshakes, 72 buffers.
`torch._foreach_div_` does the same for the averaging: one multi-tensor kernel
instead of 72 `div_` launches.

Per-parameter operation order is unchanged from `serial` — every gradient is
still summed over DP, then divided, then (for the replicated LayerNorms) summed
over TP. That matters for comparing the numerics.

## 6. How the numbers changed

**Non-coalesced:** NCCL calls are spread across the range.

![Non-coalesced gradient synchronization](images/grad-sync-non-coalesced.png)

**Coalesced:** the calls are bunched into one NCCL group.

![Coalesced gradient synchronization](images/grad-sync-coalsced.png)

### 6.1 The `grad-sync` range, profiled

nsys, rank 0, steps 3–6, four H100s at TP=2 with sequence parallelism, batch 128
× sequence 256 — the same recipe as optimizations 1 and 2.

| metric | serial | coalesced |
| --- | --- | --- |
| NVTX width, i.e. CPU time | 4.11 ms | **0.83 ms** |
| GPU work items launched inside | 162 | **3** |
| of which NCCL collectives | 90 | **2** |
| NCCL GPU time | 1.51 ms | **1.92 ms** |
| median collective | 5.4 µs | 1490.1 µs |
| largest collective | 615.9 µs | 2535.1 µs |

Two things to read here.

**The collective count went exactly where it was designed to go**: 90 → 2, one
batch per process group. And the kernel-launch diff for the whole step accounts
perfectly, which is the sign that nothing unexpected moved:

```
ncclDevKernel_AllReduce_Sum_f32_RING_LL    94  ->    6     -88
vectorized_elementwise_kernel             376  ->  304     -72   (the div_ calls)
multi_tensor_apply_kernel                  17  ->   18      +1   (the _foreach_div_)
                                                          -----
kernels launched per step                1439  -> 1280    -159
```

**The NCCL GPU time went *up*, from 1.51 ms to 1.92 ms.** This is not a
measurement error and it is not a regression in the usual sense. An NCCL
kernel's duration includes the time it sits waiting for its peers to arrive, so
when 90 separate collectives become 2, the skew between ranks that used to be
spread thinly across 90 short kernels is now concentrated inside 2 long ones.
The wire is not slower; the waiting is simply attributed differently. The honest
summary of stage 1 is therefore narrower than "the sync got faster": **the CPU
cost of the sync fell by 3.3 ms and the GPU cost did not improve.**

## 7. Stage 2 — flat buckets

Coalescing stopped issuing 90 collectives, but it did not change what those
collectives carry: 90 separate buffers, most of them a few kilobytes. NCCL's
ring and tree algorithms need a message large enough to keep every channel
busy, so 90 small messages under one `ncclGroupStart` still leave the wire
mostly idle. Stage 2 copies the gradients into a few contiguous buffers first
and reduces those.

Pack, reduce, average, unpack:

```544:551:train/distributed.py
    def all_reduce_copying(self, dp_group: dist.ProcessGroup, dp_size: int) -> None:
        """Pack, reduce, average, unpack — for impls that do not own ``param.grad``."""
        # Validate every bucket before touching the wire: a RuntimeError raised
        # between two collectives would leave the other ranks waiting.
        grads = [bucket.grads() for bucket in self.buckets]

        for bucket, bucket_grads in zip(self.buckets, grads):
            torch._foreach_copy_(bucket.views, bucket_grads)
```

### 7.1 What actually reduced

The NCCL **call** count does not move — stage 1 already took it to 2, and the
bucket reduces are wrapped in the same coalescing manager. What changes is the
number of buffers inside those two calls:

| | serial | coalesced | bucketed |
| --- | --- | --- | --- |
| NCCL group launches per step | 90 | **2** | 2 |
| buffers moved inside them | 90 | 90 | **24** |
| — of which data-parallel | 72 | 72 | **6** |
| — of which tensor-parallel (SP LayerNorms) | 18 | 18 | 18 |

The TP side is still 18 separate tensors: stage 6 folds those into buckets too.

### 7.2 The numbers

Wall clock from `tools/check_grad_sync.py`, four H100s, 50 calls, and
throughput from unprofiled 60-step runs at batch 8. These are not nsys
captures, so they are not directly comparable to the table in section 6.

| | serial | coalesced | bucketed |
| --- | --- | --- | --- |
| `sync_gradients`, TP=2 × DP=2 + SP + MoE | 2.53 ms | 1.03 ms | **0.64 ms** |
| `sync_gradients`, pure DP=4, dense | 1.93 ms | 1.49 ms | **0.42 ms** |
| throughput, batch 8 | 145.2k tok/s | 154.6k tok/s | **158.1k tok/s** |
| loss at steps 20 / 40 / 60 | 10.5605 / 9.4264 / 8.3507 | identical | identical |

Unlike stage 1, this one moves GPU time rather than CPU time: fewer, larger
messages is a change to the transfer itself.

### 7.3 Bigger buckets are strictly better — for now

Sweeping the cap on the same configuration:

| cap | buckets | sync time |
| --- | --- | --- |
| 5 MiB | 18 | 1.00 ms |
| 25 MiB | 5 | 0.64 ms |
| 100 MiB | 1 | 0.53 ms |

Monotone, which is worth recording because it means **25 MB is not yet the
right default**. In a synchronous sync there is nothing to trade against
message efficiency, so one giant bucket wins. The 25 MB figure — DDP's default
— only becomes an optimum in stage 4, where smaller buckets complete earlier in
backward and leave more collectives free to overlap with compute. If stage 4
does not show 25 MB beating 100 MB, that is evidence the overlap is not working.

### 7.4 The 219.5 MiB this costs, and how stage 3 gets it back

The bucket buffers are a **second complete copy of every gradient on the rank**.
The arithmetic is exact:

```
57,536,000 local parameters × 4 bytes (fp32) = 230,144,000 B = 219.5 MiB
```

which is precisely what the layout line reports:

```
[grad-sync] bucketed: 72 gradient tensors -> 6 buckets, 219.5 MiB (cap 25 MiB, largest 98.2 MiB)
```

(The 98.2 MiB bucket is the token embedding: 50258 × 512 floats. It is
replicated rather than TP-sharded, so it exceeds the cap on its own and gets a
bucket to itself rather than being split.)

**Why a second copy is unavoidable in stage 2.** Autograd's `AccumulateGrad`
allocates `param.grad` wherever the caching allocator has room — 72 separate
tensors, scattered. Stage 2 cannot change where they live, so the only way to
get them contiguous is to allocate somewhere contiguous and copy. The originals
stay allocated throughout, because the optimizer reads `param.grad`, so the two
sets coexist for the whole step.

**How stage 3 reclaims it.** Instead of copying into the bucket, point
`param.grad` *at* the bucket: `param.grad = flat.narrow(0, offset, n).view_as(param)`.
`AccumulateGrad` accumulates in place when `.grad` already exists with a
matching shape, so gradients land in the flat buffer directly, the scattered
per-parameter tensors are never allocated, and both copies disappear. The views
already exist — `_GradBucket` builds them today as pack/unpack destinations;
stage 3 just hands them to `param.grad` instead. (The catch, and the reason it
is its own stage: `optimizer.zero_grad(set_to_none=True)` destroys those views
every step and has to be replaced by zeroing the buffers and re-attaching.)

**How big is 219.5 MiB?** Two very different answers, and both matter.

In absolute terms it is nothing. An H100 has 80 GB, so this is **0.27% of the
card** — unmeasurable next to activations at batch 128.

Relative to the model it is not nothing. Per rank, this model's persistent
state is:

| | size |
| --- | --- |
| fp32 weights (57.5M params) | 219.5 MiB |
| gradients | 219.5 MiB |
| AdamW `exp_avg` + `exp_avg_sq` | 439.0 MiB |
| **total** | **878 MiB** |
| stage 2's staging buffers | +219.5 MiB (**+25%**) |

A 25% increase in the weights-plus-optimizer footprint scales linearly with
parameter count, and the whole point of a memory budget is that it is spent at
the margin: for a model sized to fill the card, duplicating the gradients is the
difference between fitting and not. That is why `DistributedDataParallel` uses
the view trick rather than copies, and why stage 3 is not optional polish.

The copies also cost bandwidth, not just capacity. Packing reads 219.5 MiB and
writes 219.5 MiB, unpacking does the same — roughly 0.9 GB of HBM traffic per
step, or about 0.27 ms at H100's ~3.3 TB/s. So stage 3 should make the sync
*faster* as well as smaller, and that is the prediction to check when it lands.

## 8. Stage 3 — gradients that live in the buckets

One idea: **stop copying gradients into the bucket, and instead make the bucket
the place they were written in the first place.** Everything below is mechanics,
and all of the mechanics are about where `param.grad` physically lives.

### 8.1 Where gradients live by default

When `loss.backward()` runs, autograd walks the graph backwards and reaches, for
each parameter, a node called `AccumulateGrad`. Its job is to put the computed
gradient into `param.grad` — and it allocates that tensor **wherever the CUDA
caching allocator has room**. One separate tensor per parameter, scattered
across the heap in no particular arrangement:

```
norm1.weight.grad  ->  0x7f00_1000   (2 KB)
norm1.bias.grad    ->  0x7f00_9400   (2 KB)      ... nowhere near the first
fc1.weight.grad    ->  0x7f03_2000   (1 MB)
```

That scattering is the root of this whole document. NCCL can only send one
*contiguous* region per message, so 72 scattered gradients means 72 messages.

### 8.2 What stage 2 had to do about it, and why the copy was unavoidable

Stage 2 allocated a contiguous buffer and shuffled data through it:

```544:556:train/distributed.py
    def all_reduce_copying(self, dp_group: dist.ProcessGroup, dp_size: int) -> None:
        """Pack, reduce, average, unpack — for impls that do not own ``param.grad``."""
        # Validate every bucket before touching the wire: a RuntimeError raised
        # between two collectives would leave the other ranks waiting.
        grads = [bucket.grads() for bucket in self.buckets]

        for bucket, bucket_grads in zip(self.buckets, grads):
            torch._foreach_copy_(bucket.views, bucket_grads)

        self._all_reduce_flats(dp_group, dp_size)

        for bucket, bucket_grads in zip(self.buckets, grads):
            torch._foreach_copy_(bucket_grads, bucket.views)
```

The unpack at the end is not optional, and it is worth being explicit about why:
**the optimizer reads `param.grad`.** `AdamW` iterates `param_groups` and looks
at each `param.grad`, and so does `clip_grad_norm_`. Reduce the flat buffer and
stop there and the averaged values sit somewhere nothing downstream reads, while
the optimizer steps on rank-local gradients. Hence two full copies of the
gradient data per step, and two sets of buffers alive at once.

### 8.3 The change

The slices already existed — stage 2 built them as copy destinations:

```365:368:train/distributed.py
            self.views.append(
                self.flat.narrow(0, offset, param.numel()).view_as(param)
            )
            offset += param.numel()
```

`narrow` takes a 1-D slice of `flat` *without copying*: the result shares
storage, just starting at a different offset. `view_as` reshapes that slice to
the parameter's shape, again without copying. So `views[i]` is a tensor that
looks exactly like `param.grad` should, whose bytes physically live inside
`flat`. Stage 3 is one assignment per parameter:

```645:661:train/distributed.py
    def attach_views(self) -> None:
        """Point every ``param.grad`` at its slice of its bucket's buffer.
        ...
        """
        for bucket in self.buckets:
            for param, view in zip(bucket.params, bucket.views):
                param.grad = view
```

and the memory picture becomes:

```
flat  ->  0x7f01_0000  [ ========================= 25 MB ========================= ]
                         ^              ^                ^
norm1.weight.grad  ------+              |                |
norm1.bias.grad  -----------------------+                |
fc1.weight.grad  ----------------------------------------+
```

There are no separate gradient tensors any more. `param.grad` *is* a window onto
the flat buffer.

### 8.4 Why autograd cooperates

This works because of one detail in `AccumulateGrad`, which behaves differently
depending on whether `param.grad` already exists:

* **`param.grad is None`** — autograd can *steal* the incoming gradient: it takes
  ownership of the tensor it just computed and assigns it straight to
  `param.grad`. Free, no copy.
* **`param.grad` already exists** with a matching shape — autograd does an
  in-place add instead: `param.grad += incoming`.

The second branch is the one stage 3 rides on. Because `param.grad` is a view
into `flat`, `param.grad += incoming` writes *through the view*, straight into
the flat buffer. By the time backward finishes, the buffer holds exactly what
stage 2 was copying into it, so packing has nothing to do; and because the
optimizer reads `param.grad`, which is that same memory, unpacking has nothing
to do either. The sync collapses to a reduce:

```558:561:train/distributed.py
    def all_reduce_in_place(self, dp_group: dist.ProcessGroup, dp_size: int) -> None:
        """Reduce the buffers autograd already accumulated into."""
        self.assert_owns_grads()
        self._all_reduce_flats(dp_group, dp_size)
```

### 8.5 The catch, and why this is its own stage

Look again at that first branch. `optimizer.zero_grad(set_to_none=True)` sets
every `param.grad = None`, which is exactly what puts autograd back into steal
mode. Run it and the next backward allocates fresh scattered tensors,
`param.grad` no longer points into `flat`, and the connection is silently
severed.

The failure mode is the worst kind. The all-reduce still runs and still
succeeds, because `flat` is still a perfectly valid buffer — it just contains
whatever was left in it last step. The optimizer then steps on gradients that
were never averaged across the data-parallel group, every replica drifts in its
own direction, and **nothing raises anywhere**. It surfaces only as a run that
mysteriously converges worse.

So two things had to change. A zeroing method that keeps the views attached:

```663:675:train/distributed.py
    def zero_grad(self, overlap: bool = False) -> None:
        """Clear the gradients in place, leaving the views attached.
        ...
        """
        torch._foreach_zero_([bucket.flat for bucket in self.buckets])
        self.attach_views()
```

Note what replaces what: instead of *freeing* the gradient tensors, it zeroes the
buffer in place and re-points the views. The training loop now calls
`zero_gradients(...)`, which dispatches to this for an impl that owns the
gradients and to the ordinary `optimizer.zero_grad(set_to_none=True)` otherwise,
so nothing changes for `serial`, `coalesced` or `bucketed`. This is the first
stage the training loop has to cooperate with at all.

And a guard that converts the silent corruption into a loud error — one pointer
comparison per tensor, checked before anything touches the wire:

```693:695:train/distributed.py
        for bucket in self.buckets:
            for name, param, view in zip(bucket.names, bucket.params, bucket.views):
                if param.grad is None or param.grad.data_ptr() != view.data_ptr():
```

It is not decorative. A standalone test confirms it passes after a real backward,
that a second backward genuinely adds into the same buffer, and that it **fires**
the moment `set_to_none=True` drops the views, naming the offending parameter.

`tools/check_grad_sync.py` gained a matching section, because the equivalence
table on its own cannot test stage 3: the harness hands each impl its gradients,
so it never exercises the actual claim, which is that a *real* backward
accumulates into the buffer. The new check re-runs the same forward/backward with
the views attached and verifies both that the views survived and that
accumulating into a zeroed buffer gives bitwise the same gradients as letting
autograd steal fresh ones.

### 8.6 The numbers

| | serial | coalesced | bucketed | bucketed-views |
| --- | --- | --- | --- | --- |
| `sync_gradients`, TP=2 × DP=2 + SP + MoE | 2.83 ms | 1.01 ms | 0.63 ms | **0.39 ms** |
| `sync_gradients`, pure DP=4, dense | 1.93 ms | 1.48 ms | 0.42 ms | **0.31 ms** |
| throughput, batch 8 | 147.6k tok/s | 154.9k tok/s | 154.9k tok/s | **159.3k tok/s** |
| peak memory allocated | 1191.2 MiB | 1191.2 MiB | 1411.6 MiB | **1190.6 MiB** |
| loss at steps 30 / 60 | 10.2605 / 8.6312 | identical | identical | identical |

Both predictions from [section 7.4](#74-the-2195-mib-this-costs-and-how-stage-3-gets-it-back)
hold. `bucketed` costs **+220.4 MiB** over `serial`, which is the 219.5 MiB of
staging buffers to within a rounding error, and `bucketed-views` gives all of it
back — landing 0.6 MiB *below* `serial`, confirming there is no separate gradient
storage left at all. Removing the HBM traffic was predicted to be worth about
0.27 ms and measured at **0.24 ms** (0.63 → 0.39).

Stage 3 is not free: giving up the steal means every gradient takes one extra
read-modify-write, since autograd now computes into a temporary and adds it into
the view rather than handing the temporary over. That is the trade — one extra
pass over the gradient data against the four that packing and unpacking cost —
and it comes out clearly ahead.

**A caveat on how the memory shows up.** The measurement above is at batch 1,
where gradient storage is what sets the peak. At batch 8, `bucketed` and
`bucketed-views` both peak at 2.32 GiB, because the two reach their peak at
different moments: `bucketed` during the sync, with both gradient copies live
and activations already freed, and `bucketed-views` during backward, with
activations at maximum. The saving is real and always present, but it only
*shows up in peak memory* when gradient storage is the binding constraint. At
large batch it buys headroom rather than a lower number.

One side effect worth noting: `bucketed-views` raises *reserved* memory (1438 vs
1340 MiB) even as allocated drops — allocator fragmentation from the transient
per-parameter tensors autograd now creates during backward before adding them
into the views.

### 8.7 Why this stage exists

The memory and the 0.24 ms are real, but neither is the reason stage 3 is on the
list. The reason is stage 4.

Overlapping the collectives with backward means firing a bucket's all-reduce from
an autograd hook the moment that bucket's last gradient is accumulated, while the
rest of backward is still running. That is only possible if the bucket's contents
are **final** at that moment. Under stage 2 they are not: the bucket holds
nothing until the pack step runs, and the pack step can only run once backward has
completely finished — which is precisely the serialisation stage 4 exists to
break. Stage 3 is what makes a bucket complete the instant autograd writes the
last gradient into it.

That is also why `DistributedDataParallel` uses the view trick rather than
copies. It is not primarily a memory optimisation; it is the precondition for
overlap.

## 9. Stage 4 — overlapping the sync with backward

### 9.1 The idea: move the collectives rather than shrink them

Every earlier stage made the gradient collectives cheaper — fewer of them
(coalesced), then larger and better shaped for the wire (bucketed), then free of
packing copies (bucketed-views). All of them still ran in the same *place*:
after `loss.backward()` returned, inside the `grad-sync` range, with the GPU
doing no arithmetic for the whole duration. That is Cost B, and no amount of
making the collectives cheaper touches it.

Stage 4 does not make them cheaper at all. It moves them earlier, into backward
itself. Autograd walks the network back to front, so by the time it is working
on layer 1 the gradients for layer 4 have been final for milliseconds. There is
no reason to sit on them. If you can detect the moment a bucket's last gradient
has been written, you can fire that bucket's all-reduce right there and let it
fly on NCCL's stream while autograd keeps computing the layers in front of it.
By the time backward returns most of the traffic has already happened, and
`sync_gradients` has nothing left to do but wait.

Two things already in place are what make this possible rather than merely
desirable.

**Stage 3's gradient ownership.** `param.grad` is a view into the bucket's flat
buffer, so `AccumulateGrad` writes through it into the buffer directly. A
bucket's buffer is therefore genuinely final the instant its last gradient is
accumulated — nothing further needs to happen to it. Under stage 2's copy-based
bucketing there was still a packing step, and a packing step can only run once
backward is over, so there would be nothing to overlap.

**The bucket ordering.** Buckets are partitioned in reverse `named_parameters()`
order:

```453:459:train/distributed.py
        for name, param in reversed(list(model.named_parameters())):
            if not param.requires_grad:
                continue
            key = (param.dtype, param.device, id(param) in sp_param_ids)
            names, params = groups.setdefault(key, ([], []))
            names.append(name)
            params.append(param)
```

The `reversed` is what matters here — the third component of the grouping key
arrives later, in [stage 6](#10-stage-6--the-last-serial-loop). It was
established back in stage 2, where it bought nothing, precisely so stage 4 would
not have to re-derive it. Bucket 0 holds the last layers'
parameters, which autograd produces first, so it completes early in backward and
gets the most compute to hide behind. The final bucket holds the first layer's
parameters, whose gradients are by definition the last thing backward produces —
that one cannot be hidden at all, and it is what remains in `grad-sync`.

### 9.2 Detecting when a bucket is full

A counter per bucket plus a hook per parameter. The counter lives on the bucket
alongside a handle for the in-flight collective:

```370:374:train/distributed.py
        # Overlap bookkeeping, reset once per step. ``pending`` counts the
        # gradients still to be accumulated; when it reaches zero the buffer is
        # final and can be reduced. ``work`` is the in-flight collective.
        self.pending = 0
        self.work: dist.Work | None = None
```

Every parameter in the bucket gets a `register_post_accumulate_grad_hook`, which
autograd calls after that parameter's `.grad` has been fully accumulated. The
hook decrements, and whichever parameter happens to drain the counter to zero
launches the reduce:

```569:585:train/distributed.py
        def hook(_param: torch.nn.Parameter) -> None:
            if not self.overlap_enabled:
                return
            bucket.pending -= 1
            if bucket.pending == 0:
                # async_op=True hands the collective to NCCL's own stream. The
                # dependency on this gradient actually being written is NCCL's
                # to enforce: it records an event on the current (backward
                # compute) stream and waits on it, so the reduce cannot start
                # early. Nothing may touch bucket.flat between here and wait(),
                # which is why the averaging happens in finish_overlapped().
                bucket.work = dist.all_reduce(
                    bucket.flat,
                    op=dist.ReduceOp.SUM,
                    group=self.dp_group,
                    async_op=True,
                )
```

The hook ignores its parameter argument entirely — it does not care *which*
parameter completed, only that one did. The closure captures the bucket, so each
bucket's parameters share a hook instance that knows which counter to touch.

`async_op=True` is the whole point: it returns immediately with a `Work` handle
instead of blocking, putting the collective on NCCL's own stream so it runs
concurrently with the backward kernels still being issued on the compute stream.
The obvious worry — that NCCL might start reading `bucket.flat` before the
gradient write actually lands on the GPU — is not ours to solve. The hook runs on
the CPU during backward, but NCCL records an event on the current (backward
compute) stream and makes its own stream wait on it, so the ordering is enforced
on the device.

What is then left for `sync_gradients` is to collect the handles and average:

```629:640:train/distributed.py
    def finish_overlapped(self, dp_size: int) -> None:
        """Wait for the in-flight reduces, then average."""
        self.assert_owns_grads()
        self.assert_all_launched()

        for bucket in self.buckets:
            bucket.work.wait()
            bucket.work = None
        # Deferred to here rather than done in the hook: dividing bucket.flat
        # while its all-reduce is in flight would race with NCCL.
        torch._foreach_div_([bucket.flat for bucket in self.buckets], dp_size)
        self.overlap_enabled = False
```

### 9.3 The numbers

nsys, rank 0, four steps, four H100s at TP=2 × DP=2 with sequence parallelism and
MoE — `bucketed-views` and `overlapped` captured back to back on the same
configuration, so the two columns are directly comparable.

| | bucketed-views | overlapped |
| --- | --- | --- |
| step period | 66.19 ms | **65.09 ms** |
| `forward` CPU | 19.76 ms | 18.56 ms |
| `backward` CPU | 16.31 ms | 16.73 ms |
| `grad-sync` CPU | 0.62 ms | 0.61 ms |
| `optimizer` CPU | 1.95 ms | 1.88 ms |
| NCCL streams in use | 7 only | 7 **and 19** |
| DP all-reduce, per step | 1.49 ms (stream 7) | 1.53 ms (stream 19) |
| — of which concurrent with compute | **0.000 ms** | **0.735 ms (48.1%)** |

The headline is the last row. Under `bucketed-views` the concurrency is not
merely low, it is exactly zero: every NCCL kernel sits on stream 7 in a window
where no compute kernel is running. Under `overlapped` a second NCCL stream
appears carrying 6 kernels per step — one per bucket — and just under half of
their duration is spent alongside backward's compute.

**What did *not* change is as informative.** `grad-sync`'s CPU width barely
moves, 0.62 → 0.61 ms, which looks like the optimisation did nothing. It is
measuring the wrong thing: the range still contains a `wait()` per bucket and
the `_foreach_div_`, and the wait for the *last* bucket is genuinely exposed. The
win is not that `grad-sync` got shorter; it is that 0.735 ms of wire time per
step moved inside `backward`, which is why the step period drops by 1.1 ms while
every individual phase looks roughly the same.

### 9.4 Where the overlap happens, and where it cannot

Per bucket, averaged over the four steps:

| bucket | all-reduce | hidden | % hidden |
| --- | --- | --- | --- |
| 0 | 404.3 µs | 135.2 µs | 33.4% |
| 1 | 210.6 µs | 205.2 µs | **97.5%** |
| 2 | 187.3 µs | 182.2 µs | **97.3%** |
| 3 | 168.7 µs | 163.7 µs | **97.0%** |
| 4 | 165.6 µs | 48.7 µs | 29.4% |
| 5 | 392.8 µs | 0.0 µs | **0.0%** |
| total | 1529.3 µs | 735.0 µs | 48.1% |

Buckets 1–3 are what the stage was designed to produce: essentially perfect
hiding, because they complete in the middle of backward with layers still to
compute behind them.

Bucket 5 at 0% is not a bug — it is the structural floor described in section
9.1. It holds the token embedding, the largest bucket at 98.2 MiB, and the
embedding's gradient is the last thing backward produces. There is nothing left
to hide it behind. It alone accounts for 393 µs of the 794 µs per step that
remains exposed, which makes it the obvious target for stage 6 or a bucket-split.

Buckets 0 and 4 at roughly 30% are the open question. Bucket 0 fires earliest and
should have the *most* compute available to it, so a third hidden is the opposite
of the expectation. The leading suspect is `CUDA_DEVICE_MAX_CONNECTIONS=1`, set in
`train/train.py`, which funnels every stream into one hardware channel and can
serialise work that is logically concurrent. Re-running with it set to 8 does
shorten the step a little further, to 64.20 ms, but the hidden fraction does not
improve (46.9%), so the variable is not the explanation. On a single four-step
capture that difference is within noise and should not be reported as a result
until it is repeated.

### 9.5 Stage 5, skipped

Stage 5 was to make the overlap safe under the pipeline schedule, where each
parameter accumulates once per micro-batch rather than once per step. An
overlapping impl fires a bucket the moment its pending counter drains, so under
pipelining the first micro-batch's hooks would reduce a *partial* gradient and
every later micro-batch would add into a buffer that had already been averaged.

It was skipped because the cheap half of it is sufficient: rather than gating
the hooks on the last micro-batch, `resolve_grad_sync_impl` simply refuses the
overlap and falls back to `bucketed-views`, loudly, whenever there is more than
one backward per step.

```880:889:train/distributed.py
    if impl in GRAD_SYNC_OVERLAP_IMPLS and backward_passes_per_step > 1:
        fallback = "bucketed-views"
        if is_main_process():
            print(
                f"[grad-sync] {impl!r} needs exactly one backward per step but this "
                f"run does {backward_passes_per_step}; falling back to {fallback!r}.",
                flush=True,
            )
        return fallback
    return impl
```

The pipeline path therefore keeps stages 1 through 3 — the sync is still 0.40 ms
instead of 2.55 ms — and loses only the overlap, which
[section 12](#12-what-this-generalises-to) argues was not paying for itself here
anyway. The alternative was a correctness-critical interaction between autograd
hooks and the pipeline schedule in exchange for an effect too small to measure.

## 10. Stage 6 — the last serial loop

Every implementation from `coalesced` onward ends the same way: a walk over the
replicated LayerNorms, summing each gradient across the tensor-parallel group.
On this model that is 18 tensors of about 2 KB — precisely the latency-bound
shape the preceding stages exist to eliminate, left in place deliberately so
that comparing any two impls isolated the change to the *data-parallel* reduce.

Stage 6 removes it. The mechanism is not new: it is exactly the step from
`coalesced` to `bucketed` ([section 7](#7-stage-2--flat-buckets)), applied to the
TP reduce. `_sync_sequence_parallel_grads` already batched its 18 all-reduces
into one coalescing group, so the launch overhead was already gone; what remains
is that NCCL is still moving 18 separate 2 KB buffers, and 18 small messages do
not use the wire the way one 36 KiB message does.

### 10.1 Giving the replicated weights their own buckets

A whole-buffer TP reduce is only expressible if a buffer contains replicated
gradients and nothing else. So the bucket grouping key gains a third component:

```445:459:train/distributed.py
        sp_param_ids: set[int] = set()
        if mpu.sequence_parallel_is_enabled():
            sp_param_ids = {
                id(param)
                for param in model.parameters_for_sequence_parallel_allreduce()
            }

        groups: dict[tuple, tuple[list[str], list[torch.nn.Parameter]]] = {}
        for name, param in reversed(list(model.named_parameters())):
            if not param.requires_grad:
                continue
            key = (param.dtype, param.device, id(param) in sp_param_ids)
            names, params = groups.setdefault(key, ([], []))
            names.append(name)
            params.append(param)
```

The key change is `id(param) in sp_param_ids`, which splits the parameters into
two families that are then packed independently. Note what it does *not* do:
every gradient is still in a bucket, replicated ones included, because they need
the DP average as much as anything else. This is worth stressing because getting
it wrong is the one real bug stage 2 produced — excluding the SP parameters from
the buckets also excludes them from the average they still require, and
`tools/check_grad_sync.py` caught it as a relative error of 1.61.

The bucket layout reports the split:

```496:499:train/distributed.py
        tp_buckets = [bucket for bucket in self.buckets if bucket.needs_tp_sum]
        if tp_buckets:
            tensors = sum(len(bucket.params) for bucket in tp_buckets)
            kib = sum(bucket.nbytes for bucket in tp_buckets) / 1024
```

```
[grad-sync] bucketed: 72 gradient tensors -> 6 buckets, 84.2 MiB
            (cap 25 MiB, largest 22.1 MiB); 1 of them hold the 18 replicated
            tensors needing a TP sum (36.0 KiB)
```

One bucket, 36 KiB, holding all 18. The TP sum is then a single collective:

```518:525:train/distributed.py
        flats = [bucket.flat for bucket in self.buckets if bucket.needs_tp_sum]
        if not flats:
            return

        coalescing_manager = _coalescing_manager_or_none()
        if coalescing_manager is None or len(flats) == 1:
            for flat in flats:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=tp_group)
```

### 10.2 Two reduces, one buffer, in order

The SP bucket is reduced twice per step against the same memory: a DP average
and a TP sum. Those must not overlap, and they must happen in that order, since
`serial` averages before it sums and the whole point of the exercise is to match
`serial`.

Nothing special was needed to arrange it. The SP bucket's DP reduce is
hook-fired during backward like every other bucket's, and the TP sum runs after
`finish_overlapped` has already waited on it:

```832:835:train/distributed.py
    buckets = _get_grad_buckets(model, bucket_size_mb)
    buckets.finish_overlapped(get_data_parallel_world_size())
    if mpu.sequence_parallel_is_enabled():
        buckets.sum_sequence_parallel(mpu.get_tensor_model_parallel_group())
```

The `wait()` inside `finish_overlapped` is what serialises the two. This is the
same ordering argument as the hooks in [section 9.2](#92-detecting-when-a-bucket-is-full),
one level up: there, NCCL's stream event orders the reduce behind the gradient
write; here, the host-side wait orders the TP sum behind the DP reduce.

## 11. Stage 7 — clipping and the optimizer

Stage 7 is the one stage with no collective in it. By this point the gradient
sync is 0.40 ms out of a ~21 ms step and there is nothing left to win there, so
the question becomes what *else* in the step is visiting 72 tensors one at a
time now that they are sitting in 6 contiguous buffers.

Two things are: gradient clipping and the optimizer update.

### 11.1 Clipping over the flat buffers

`torch.nn.utils.clip_grad_norm_` is not naive — it already batches through
`torch._foreach_norm` and `torch._foreach_mul_`, so unlike the gradient sync
there is no launch-count collapse available. What is available is that it still
reads 72 tensors where 6 whole buffers would do, and its rescale writes 72
tensors instead of 6:

```964:971:train/distributed.py
    buckets.assert_owns_grads()
    flats = [bucket.flat for bucket in buckets.buckets]
    total_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(flats)))
    # Same shape as the stock implementation, clamp included: a gradient norm
    # under the threshold must be left alone, not scaled *up* toward it.
    clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    torch._foreach_mul_(flats, clip_coef)
    return total_norm
```

This only works where the gradients actually live in the buffers, so it is gated
on an owning impl and falls back to the stock call otherwise. It is also behind
its own flag, `--clip-from-buckets`, rather than being switched on with the
bucketing, because of what it does to the numbers.

**This is the only change in the entire sequence that is not reduction-order
equivalent on the gradients.** Summing 6 buffer norms is a different reduction
than summing 72 parameter norms, so the total norm differs in the last bits
(measured: 1.05e-07 relative), and that difference lands on the clip
*coefficient*, which multiplies every gradient. The harness checks it explicitly
by probing the norm with `float("inf")` and then clipping to half the measured
value, so the rescale path is actually exercised rather than being clamped away:

```
=== gradient clipping: flat buckets vs torch.nn.utils ===
  clipping to 0.5411 (half the measured norm 1.0821)
total norm                0.00e+00    1.05e-07       1e-05   [ok]
clipped gradients         1.86e-09    1.94e-07       1e-05   [ok]
```

Worth recording that neither version computes the true global norm under tensor
parallelism — each rank sees only its own shards — but that is a pre-existing
property of the training script, not something this stage introduced.

### 11.2 The fused optimizer

AdamW's default `foreach` path issues one multi-tensor launch per *operation* in
the update. The `fused=True` path does the entire update in a single kernel.

```113:119:train/trainer.py
    # The fused kernel does the whole update for every parameter in one launch
    # instead of one per tensor per operation. It needs every parameter on CUDA,
    # so a CPU run silently keeps the default path rather than raising.
    fused = args.fused_optimizer and all(p.is_cuda for p in model.parameters())
    return torch.optim.AdamW(
        groups, lr=args.learning_rate, betas=(args.beta1, args.beta2), fused=fused
    )
```

This is three lines and a flag, it has nothing to do with gradient
synchronisation, and it is the largest single throughput improvement in this
document.

### 11.3 The numbers

Throughput at batch 8, four H100s, TP=2 × DP=2 with SP and MoE, 120 steps with
the window read from steps 81–120 so that Triton compilation and cuBLAS
autotuning are excluded. The configurations that matter were repeated three
times, because the first sweep put `fused` *below* `overlapped`, which cannot be
a real effect — stage 6 only replaces a collective, it never adds work.

| impl | run 1 | run 2 | run 3 | spread |
| --- | --- | --- | --- | --- |
| `bucketed-views` | 145.8k | 152.8k | 154.8k | 9.0k |
| `overlapped` | 146.1k | 144.2k | 145.5k | 1.9k |
| `fused` | 147.3k | 142.8k | 141.1k | 6.2k |
| `fused` + clip-from-buckets + fused optimizer | **156.3k** | **160.7k** | **164.1k** | 7.8k |

Run-to-run spread on a *single* configuration reaches 9k tok/s, so the first
three rows are one result, not three: at this model size the choice between
`bucketed-views`, `overlapped` and `fused` cannot be resolved. Only the last row
separates, and it separates cleanly — every one of its three runs beats every
run of the other three rows.

The decomposition, measured once each in the first sweep, puts the credit mostly
on the optimizer:

| configuration | tok/s |
| --- | --- |
| `serial` | 138.7k |
| `fused` | 144.7k |
| `fused` + clip-from-buckets | 151.8k |
| `fused` + fused optimizer | **163.4k** |
| `fused` + both | **165.8k** |
| `fused` + both, `CUDA_DEVICE_MAX_CONNECTIONS=8` | 166.1k |

Against the noise floor established above, the fused optimizer alone (+18.7k
over `fused`) is the only one of the two that is unambiguously real; clipping
(+7.1k) is at the edge of what a single run can claim. The connections=8 row is
well inside noise and should not be read as anything, which is the same
conclusion [section 9.4](#94-where-the-overlap-happens-and-where-it-cannot)
reached from the profile.

### 11.4 What the losses say

Loss after 120 steps, which is a far more sensitive equivalence check than the
harness because errors compound:

| configuration | loss |
| --- | --- |
| `serial` | 6.9824 |
| `bucketed-views` | 6.9824 |
| `overlapped` | 6.9824 |
| `fused` | 6.9824 |
| `fused` + fused optimizer | 6.9819 |
| `fused` + clip-from-buckets | 6.9835 |
| `fused` + both | 6.9834 |

Every gradient-sync implementation holds the loss at *exactly* 6.9824 — stages 1
through 6 are bitwise identical over 120 steps in this configuration, because a
2-rank sum has only one possible order. The two stage-7 flags are the only rows
that move, exactly as predicted: both change the arithmetic of the update rather
than the gradients, clipping through the coefficient
([section 11.1](#111-clipping-over-the-flat-buffers)) and the fused kernel
through its own operation order. A fifth-decimal drift after 120 steps is what
last-bit differences look like once compounded.

This is the payoff for building [stage 0](#4-stage-0--a-dispatcher-and-an-equivalence-harness)
first. Three of those seven rows differ from the baseline, and the document can
say which three and why without anyone having to wonder whether something broke.

## 12. What this generalises to

**Separate the two costs before optimising either.** Launch overhead (Cost A)
and exposure (Cost B) look like the same problem — "gradient sync is slow" — and
have nothing in common. Coalescing fixed A and left B at exactly zero overlap;
hooks fixed B without making a single collective cheaper. Measuring the wrong
one produces the stage-4 trap in [section 9.3](#93-the-numbers), where
`grad-sync`'s CPU width barely moved (0.62 → 0.61 ms) while 735 µs of wire time
had in fact relocated inside `backward`.

**A CPU-time optimisation pays only if you were CPU-bound.** Stage 1 is the
cleanest result here — 90 collectives into 2, 159 fewer launches — and it is
worth +7.2% at batch 8 and *nothing at all* at batch 128. Nothing about the
optimisation changed between those two numbers; the question of whether the CPU
was the bottleneck did.

**Know your noise floor before reporting anything.** Two of this document's
would-be results dissolved on repetition — `overlapped` vs `fused` and
connections=1 vs 8 — and a third was never a result at all: the first sweep's
ordering was an artifact of the first run paying for Triton compilation and
cuBLAS autotuning on a cold cache. A 9k tok/s spread on a *single*
configuration means every difference smaller than that is a coin flip, so the
only honest thing to say about the stage-4 and stage-6 comparisons is that they
could not be resolved.

**The win is often not where the report is pointed.** Six stages of increasingly
careful collective engineering made the gradient sync 6× cheaper, 2.55 → 0.40 ms.
That is a real and directly measured improvement, but 2.15 ms of a ~28 ms step
is a ceiling of under 8% even if the sync were free, and the measured `serial` →
`fused` difference (+6.0k tok/s) sits *below* the noise floor those same stages
taught us to respect. Three lines switching AdamW to its fused kernel produced
+18.7k, clearing the floor twice over, because the optimizer touches every
parameter every step while the sync had already shrunk to 0.40 ms. The
instrumentation built to evaluate the gradient sync is what made the optimizer
finding visible — but the gradient sync was never going to be the answer at this
model size, and the sync-alone timings said so from stage 3 onward.

**What does scale.** None of this argues the stages were wrong, only that this
model is too small to need them. Every cost they attack grows with model size
while the fixed costs do not: more parameters means more collectives for stage 1
to coalesce, more gradient memory for stage 3 to reclaim, a longer backward for
stage 4 to hide reduces behind, and a larger replicated-weight footprint for
stage 6's TP sum. `DistributedDataParallel` does all of it for exactly that
reason. The useful conclusion is not "skip the bucketing" but "know which
regime you are in, and measure instead of assuming".
