# Chapter 6 — MoE that composes with sequence parallelism

## Contents

- [What changed vs. chapter 5](#what-changed-vs-chapter-5)
- [Part 1 — The problem: MoE and sequence parallelism disagree](#part-1--the-problem-moe-and-sequence-parallelism-disagree)
- [Part 2 — The fix: the all-gather dispatcher](#part-2--the-fix-the-all-gather-dispatcher)
- [Part 3 — A forward pass, in shapes](#part-3--a-forward-pass-in-shapes)
- [Part 4 — Getting the backward pass right](#part-4--getting-the-backward-pass-right)
- [Part 5 — Why it does not deadlock](#part-5--why-it-does-not-deadlock)
- [Part 6 — Grouped GEMM: the expert loop becomes two kernels](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels)
- [Part 7 — How to run](#part-7--how-to-run)
- [Optimizations](#optimizations)
- [Roadmap for this chapter](#roadmap-for-this-chapter)

---

## Optimizations

Five companion reports profile this code and make it faster. Each one is a
self-contained investigation — what was measured, what the measurement got
wrong, and what fixed it.

| | report | what it found | result |
| --- | --- | --- | --- |
| 1 | [**SegmentBroadcast**](optimization1-SegmentBroadcast.md) | `--moe-grouped-gemm` was a **1.7x regression**, not a win: the per-expert bias gather's autograd-derived backward (`indexing_backward_kernel`) was taking 114 ms a step, 55% of all GPU time. Telling autograd the index is sorted turns it into a segment sum. | 283k → **586k tok/s** |
| 2 | [**A Triton kernel for the segment sum**](optimization2-TritonKernelSegmentBroadcast.md) | `torch.segment_reduce` was still **96x off the memory-bandwidth floor**, because it parallelises over the 4096 output elements rather than the 65536 rows. Two Triton kernels parallelise over rows instead. Doubles as a from-scratch Triton tutorial. | 573k → **701k tok/s** |
| 3 | [**Gradient sync**](optimization3-GradientSync.md) | `sync_gradients` issued **90 separate NCCL collectives a step**, one per parameter tensor, whose cost is flat in message size and independent of batch size. Coalescing them into 2, flattening those into 25 MiB buckets and firing the buckets from autograd hooks takes the sync from 2.55 ms to 0.40 ms and hides 48% of it inside backward. Then the largest win turns out to be three lines switching AdamW to its fused kernel. | batch 8: 139k → **166k tok/s** |
| 4 | [**Compiled routing**](optimization4-CompiledRouting.md) | The router, the TP routing sync and dispatch/combine launched **232 tiny kernels a step** in the forward pass for 3 ms of GPU work, and `masked_select` in `combine` hid a host sync that blocked the CPU for ~650 µs per layer. `--moe-compile-routing` restates each stage as a pure function and fuses it with `torch.compile`; an index-based gather replaces the `masked_select`. | batch 8: 134k → **143k tok/s** |
| 5 | [**CUDA graphs**](optimization5-CudaGraphs.md) | A batch-8 step still issued **~950 kernel launches**: 30 ms of CPU to queue 10 ms of GPU work. `--cuda-graph` captures forward, loss and backward once and replays them with a single launch per step. No fixed expert capacity is needed, because grouped GEMM plus compiled routing already makes every MoE shape static. Doubles as an introduction to warmup, capture and replay. | batch 8: 176k → **370k tok/s** |

All five are pure performance changes: loss curves agree to four decimal places
across every variant, the two optional flags in report 3 aside — those change
the arithmetic of the optimizer update rather than the gradients, and move the
loss in the fourth decimal. Between them they also make four methodological points
worth more than the speedups — an NVTX range measures CPU time and will flatter
any change that reduces kernel launches; rising GPU utilisation is a ratio and
is not evidence of a speedup; when autograd derives a backward, it derives a
general one; and a change can be real, correctly measured, and still worth
nothing, because CPU work is free whenever the GPU is the bottleneck. Report 5
is the clearest case of the last point: the same CUDA graph that doubles
throughput at batch 8 is worth 1.2% at batch 128, where the GPU was already
busy 97% of the step.

---

## What changed vs. chapter 5

Chapter 5 built a mixture of experts (router → dispatch → experts → combine) that
worked under data, tensor, and pipeline parallelism — but **explicitly refused to
run with sequence parallelism**. The trainer raised:

> `--num-moe-experts is not supported together with --sequence-parallel`

This chapter removes that restriction. MoE now composes with **sequence
parallelism (SP)** via an **all-gather token dispatcher**, the same strategy
Megatron uses (`MoEAllGatherTokenDispatcher`).

| Area | Chapter 5 | Chapter 6 |
| --- | --- | --- |
| SP + MoE | hard error at startup | **supported** |
| [`model/moe/moe_layer.py`](model/moe/moe_layer.py) | flatten → route → experts → combine | **+ all-gather the sequence shards in, scatter back out** |
| [`model/moe/experts.py`](model/moe/experts.py) | Python loop over per-expert MLPs | **+ optional grouped GEMM over the whole bank** (`--moe-grouped-gemm`) |
| [`train/train.py`](train/train.py) | guard rejecting `--sequence-parallel` with MoE | guard removed |
| Everything else (router, permute/unpermute, aux loss) | — | **unchanged** |

The router, the permute/unpermute math, and the load-balancing aux loss are all
exactly as they were in chapter 5. Two things are new, and they are independent:

1. the pair of collectives that wrap the layer, which is what lets MoE compose
   with sequence parallelism ([Parts 1–5](#part-1--the-problem-moe-and-sequence-parallelism-disagree));
2. a **grouped GEMM** expert implementation that computes the same function in
   two kernels instead of a Python loop ([Part 6](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels)).

---

## Part 1 — The problem: MoE and sequence parallelism disagree

**Sequence parallelism** shards the activation along the *sequence* dimension
across the tensor-parallel (TP) group. Between transformer blocks each of the
`tp` ranks holds a different `(batch, seq/tp, d_model)` **slice** of the tokens.
This is what makes SP valuable: the LayerNorms and the residual stream — the
parts that are otherwise *replicated* under plain TP — now cost `1/tp` the
activation memory.

The dense MLP already copes with this (see [`model/mlp.py`](model/mlp.py)): it
**all-gathers** the sequence so `fc1` sees whole tokens, then **reduce-scatters**
`fc2`'s output back to a shard. Attention does the same.

MoE cannot reuse that trick directly, for two reasons:

1. **Routing is data-dependent.** Each expert ends in a row-parallel all-reduce
   whose size is *the number of tokens that expert received this step*. If every
   TP rank routes a **different** sequence shard, the per-expert token counts
   disagree across ranks — so the ranks post mismatched collectives and NCCL
   **deadlocks** (see [Part 5](#part-5--why-it-does-not-deadlock)).
2. **Experts must see whole tokens.** An expert is a full-width FFN on
   `d_model`; a token cannot be split across ranks and still be routed and
   combined correctly.

So MoE wants the **whole token set on every rank** — exactly what SP took away.

---

## Part 2 — The fix: the all-gather dispatcher

The fix is to bracket the MoE computation with two sequence collectives, so the
experts run on the full token set and the layer still returns a sequence shard:

```
   (B, S/tp, D) shard
        │  all-gather along sequence          ◄── every rank now holds ALL tokens
        ▼
   (B, S, D) full          route → dispatch → experts → combine   (identical on every rank)
        │  scatter (split) along sequence      ◄── back to this rank's slice
        ▼
   (B, S/tp, D) shard
```

That is the entirety of the change, in
[`MoELayer.forward`](model/moe/moe_layer.py):

```python
if sequence_parallel:
    hidden_states = gather_from_sequence_parallel_region(
        hidden_states, tensor_parallel_output_grad=False
    )

# ... flatten → router → dispatch → experts → combine (all unchanged) ...

if sequence_parallel:
    output = scatter_to_sequence_parallel_region(output)
```

Because the gather reconstructs the **full sequence** on every rank, the MoE body
sees *exactly* the input it saw in chapter 5's non-SP path — so router,
dispatcher, and experts need no changes at all. The interesting part is entirely
in the two collectives and their gradients.

> **Cost.** Like Megatron's all-gather dispatcher, every rank still runs all
> experts on all tokens (each expert is TP-sharded on its FFN hidden size), so SP
> does **not** reduce the expert FLOPs. What it buys is smaller activations for
> the *rest* of the block (attention, norms, the residual stream) — the usual SP
> win — while keeping MoE exact. The compute-saving alternative (an All-to-All
> that also shards tokens across experts) is **expert parallelism**, the next
> feature on the roadmap.

---

## Part 3 — A forward pass, in shapes

Take `tp = 2` (so a 2-way TP/SP group), `batch B = 1`, `seq S = 4`,
`d_model D = 4`, `E = 3` experts, top-`k = 2`.

Between blocks the sequence is split across the two ranks:

```
rank 0 holds tokens   t0 t1        →  hidden_states = (1, 2, 4)
rank 1 holds tokens   t2 t3        →  hidden_states = (1, 2, 4)
```

**All-gather along sequence** — every rank now holds the whole sequence
(identical on both ranks):

```
rank 0:  t0 t1 t2 t3               →  (1, 4, 4)
rank 1:  t0 t1 t2 t3               →  (1, 4, 4)
```

From here it is the ordinary chapter-5 MoE on 4 tokens: the router (replicated
gate) produces identical routing on both ranks, the dispatcher permutes tokens
into per-expert blocks, each expert runs its TP-sharded FFN (ending in an
all-reduce over TP), and combine scatters the weighted outputs back:

```
combine output:  t0 t1 t2 t3       →  (1, 4, 4)   identical on both ranks
```

**Scatter (split) along sequence** — hand each rank back its own slice:

```
rank 0:  t0 t1                     →  (1, 2, 4)
rank 1:  t2 t3                     →  (1, 2, 4)
```

The layer took a `(1, 2, 4)` shard and returned a `(1, 2, 4)` shard, so it drops
straight into the residual stream between the (sequence-sharded) attention and
the next block — no other code in the block changes.

---

## Part 4 — Getting the backward pass right

The two collectives are `autograd.Function`s, so their backward passes are the
transpose of their forward. The subtle part is choosing the *right* transpose,
because a wrong choice silently scales the gradient by `tp` instead of erroring.

**Output side — `scatter_to_sequence_parallel_region`.** Forward splits the
(replicated) full-sequence output into shards; backward **all-gathers** the shard
gradients back into the full-sequence gradient. Standard.

**Input side — `gather_from_sequence_parallel_region(..., tensor_parallel_output_grad=False)`.**
This is the one to get right. The gather's backward must turn the full-sequence
gradient back into a shard. It has two options:

| `tensor_parallel_output_grad` | gather backward | correct here? |
| --- | --- | --- |
| `True` (the dense-MLP default) | reduce-scatter (**sum** across TP, then split) | ✗ double-counts |
| `False` | split only | ✓ |

Why `False`? Walk the gradient that arrives at the gather's output. The experts'
`fc1` runs with `sequence_parallel=False`, so its
`copy_to_tensor_model_parallel_region` **already all-reduces the input gradient
across the TP group** in backward. By the time the gradient reaches the gather it
is therefore the *full, already-summed* gradient of the whole token set,
identical on every rank. We only want this rank's slice of it — a plain **split**.
Reduce-scattering would sum it a second time and inflate the gradient by a factor
of `tp`.

Contrast the dense MLP, which uses the default `True`: its `fc1` runs with
`sequence_parallel=True` and does *not* all-reduce, so the gradient reaching its
gather is a per-rank partial that genuinely needs the reduce-scatter. Same
collective, opposite setting — because the experts reduce inside `fc2`/`fc1`
while the dense MLP defers the reduce to the boundary.

The upshot: forward numerics are identical to the non-SP MoE, and the gradient
w.r.t. the sharded input is exactly this rank's slice of the true full gradient.

---

## Part 5 — Why it does not deadlock

The failure mode chapter 5 was avoiding is a **collective-size mismatch**. Each
`ExpertMLP.fc2` is row-parallel and finishes with an all-reduce across the TP
group; the tensor being reduced has one row per token that expert received. For
the `tp` ranks to post *compatible* all-reduces, they must agree on
`tokens_per_expert` — the per-expert token counts.

The all-gather guarantees that agreement for free: after the gather **every rank
holds the identical full token set**, so the (replicated, fp32) router produces
identical logits → identical top-k → identical `routing_map` → identical
`tokens_per_expert`. Every expert's all-reduce is the same size on every rank, so
they line up and complete.

As a belt-and-braces measure the layer still calls `_sync_routing_across_tp`,
which broadcasts the routing decision from the group's first rank to absorb any
last-bit bf16 drift between GPUs (a single near-tie in the top-k is enough to
send one token to a different expert on one rank). With `--dropout 0.0` the
activations stay bit-identical across the group too.

---

## Part 6 — Grouped GEMM: the expert loop becomes two kernels

Everything above is about *correctness*. This part is about *speed*, and it is
motivated by a profile rather than by a deadlock.

### The problem, from a trace

Profile the SP + MoE run from [Part 7](#part-7--how-to-run) with
`nsys profile -t cuda,nvtx,cublas` and the NVTX ranges in
[`model/nvtx.py`](model/nvtx.py) spell out where a step goes. On 4×H100 with
`tp=2`, 4 layers, 8 experts, batch 8, seq 256, a steady-state step looked like
this:

| Phase | CPU wall | GPU work | Kernels |
| --- | --- | --- | --- |
| `forward` | 28.1 ms | 4.6 ms | 757 |
| `backward` | 34.5 ms | 5.8 ms | 941 |
| `grad-sync` | 10.1 ms | 2.5 ms | 386 |
| `optimizer` | 3.2 ms | 1.9 ms | 26 |
| **step** | **77.6 ms** | **14.6 ms busy (19%)** | **2110** |

The GPU was idle 81% of the time and the *median kernel ran for 3.1 µs* — less
than it costs to launch one. The job was **launch-bound**, and the single
biggest contributor was `Experts.forward`: 3.58 ms of CPU per layer to produce
0.26 ms of GPU work.

The give-away is in the NVTX labels, which carry each expert's token count:

```
expert 2 (   3 tokens)  ->  503 us of CPU
expert 4 (1234 tokens)  ->  455 us of CPU
```

**An expert with 3 tokens cost more than an expert with 1234.** Across five
steps the correlation between an expert's token count and its CPU time was only
+0.27. The cost was not the matmul — after TP sharding an average expert's `fc1`
is a `(512×512) @ (512×512)` GEMM, a couple of microseconds of H100 — it was
*per-invocation Python and dispatch overhead*, paid 8 times per layer no matter
how little work each call did.

### The fix

`torch.nn.functional.grouped_mm` is a batched GEMM that shares the weight
*shape* across groups but lets each group have a different number of rows. That
is exactly the shape of the expert problem, so the whole bank becomes one call.

[`GroupedExperts`](model/moe/experts.py) stores the same numbers as
[`Experts`](model/moe/experts.py), only **stacked** along a leading expert
dimension:

| | `Experts` (loop) | `GroupedExperts` |
| --- | --- | --- |
| `fc1` weight | `num_experts` × `(ffn/tp, d_model)` | one `(E, ffn/tp, d_model)` |
| `fc2` weight | `num_experts` × `(d_model, ffn/tp)` | one `(E, d_model, ffn/tp)` |
| parameter tensors per layer | `4 × num_experts` = 32 | **4** |

and the forward reduces to:

```python
# cumulative row counts = the group boundaries; stays on the device
offs = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

x = copy_to_tensor_model_parallel_region(permuted_tokens)   # 1 bwd all-reduce
h = grouped_mm(x, self.fc1_weight.transpose(-2, -1), offs=offs)
h = self.act(h + broadcast_bias(self.fc1_bias, row_expert, offs))
out = grouped_mm(h, self.fc2_weight.transpose(-2, -1), offs=offs)
out = reduce_from_tensor_model_parallel_region(out)          # 1 fwd all-reduce
out = out + broadcast_bias(self.fc2_bias, row_expert, offs)
```

Because the dispatcher already hands over tokens **sorted by expert**, the
cumulative counts *are* the group boundaries — no extra data movement is needed
to set this up.

Three separate wins fall out, and each is visible on a timeline:

1. **Kernel count.** ~9 kernels per expert (72 per layer) become ~5 for the
   whole bank.
2. **Collectives.** Every `ExpertMLP.fc2` was a `RowParallelLinear` ending in
   its own all-reduce, so the forward posted **8 collectives per layer**; the
   bank now reduces **once**. The same collapse happens in backward, where
   `fc1`'s `copy_to_tensor_model_parallel_region` all-reduces the input
   gradient. And since 128 of the model's 180 parameter tensors were expert
   weights, stacking them takes `grad-sync` from **202 all-reduces to ~106**
   without touching `sync_gradients` at all.
3. **No device→host sync.** The loop needed `tokens_per_expert.tolist()` to
   slice the groups, which blocks the CPU until the router's kernels retire.
   `offs` is computed and consumed on the device, so that stall is gone.

### A worked example: one forward pass through the bank

Carry [Part 3](#part-3--a-forward-pass-in-shapes)'s example forward — `tp = 2`,
four tokens, `E = 3` experts, top-`k = 2` — but widen `d_model` to 8 with
`--moe-ffn-hidden-size 16`, so `ffn/tp = 8`. Those widths are not arbitrary:
`grouped_mm` wants 16-byte-aligned strides on the last two dims of both operands,
which for a 2-byte dtype means `d_model` and `ffn/tp` must be multiples of 8.
`_grouped_mm_dtype` checks exactly this and falls back to the loop when it fails.

Say the router picked these experts:

```
routing_map        e0  e1  e2            t0 -> experts 0, 2
    t0         [    1   0   1   ]        t1 -> experts 0, 1
    t1         [    1   1   0   ]        t2 -> experts 1, 2
    t2         [    0   1   1   ]        t3 -> experts 0, 1
    t3         [    1   1   0   ]
               ------------------
tokens_per_expert   3   3   2            sum = num_tokens x topk = 8
```

**What the dispatcher hands over.** `permute` transposes the map to expert-major
order and does a *stable* descending argsort of the flattened mask, which lists
every selected `(expert, token)` slot grouped by expert:

```
permuted row:    0    1    2  |   3    4    5  |   6    7
source token:   t0   t1   t3  |  t1   t2   t3  |  t0   t2
owning expert:  └──── e0 ────┘  └──── e1 ────┘  └── e2 ──┘
```

`permuted_tokens` is `(8, 8)`. Rows are **duplicated**, not split — `t1` appears
at row 1 and again at row 3, once per expert that selected it — and `combine`
sums those two results later, weighted by the router probabilities.

**Counts become group boundaries.** `offs = cumsum([3, 3, 2]) = [3, 6, 8]`, read
as "expert 0's rows end at 3, expert 1's at 6, expert 2's at 8". The inverse
question — *which expert owns row `i`?* — is answered by
`searchsorted(offs, arange(8), right=True)`, which counts how many offsets are
`≤ i`:

```
row i:         0  1  2  3  4  5  6  7
row_expert:    0  0  0  1  1  1  2  2
```

`right=True` is what makes **empty experts** work. With counts `[3, 0, 5]` the
offsets are `[3, 3, 8]`, so row 3 sees two offsets `≤ 3` and maps to expert 2,
correctly skipping the expert that got nothing; a left-search would have handed
it to the empty expert 1. Both of these are device-side tensor ops, which is the
third win above.

**The two grouped GEMMs.** `fc1_weight` is `(E, ffn/tp, d_model) = (3, 8, 8)`,
stored `nn.Linear`-style, and the `.transpose(-2, -1)` presents it as
`(E, K, N)`, which is the layout `grouped_mm` wants. The call then computes, in
one kernel:

```
h[0:3] = x[0:3] @ fc1_weight[0].T      # expert 0, 3 rows
h[3:6] = x[3:6] @ fc1_weight[1].T      # expert 1, 3 rows
h[6:8] = x[6:8] @ fc1_weight[2].T      # expert 2, 2 rows
```

The mental model is a **block-diagonal matmul that never materializes the
block-diagonal matrix** — logically `blockdiag(x₀, x₁, x₂) @ stack(W₀ᵀ, W₁ᵀ, W₂ᵀ)`,
but the kernel just consults `offs` to pick which weight tile to load for a given
range of output rows. This is also why `torch.bmm` cannot do the job: `bmm`
requires every batch element to have the *same* row count, whereas here the
counts are jagged and change every step with the routing. The only thing shared
across experts is `K` and `N`.

The per-expert bias is then gathered one row per token, expanding `(3, 8)` into
`(8, 8)` as `[b₀, b₀, b₀, b₁, b₁, b₁, b₂, b₂]`, which is exactly what
`F.linear`'s bias would have added. (`broadcast_bias` is a thin autograd wrapper
around that gather; the forward is just `bias[row_expert]` and the interesting
part is its backward — see the next section.) GELU is elementwise, so it needs no
offsets at all. `fc2` then reuses the *same* `offs` — row `i` still belongs to
the same expert — and brings the rows back to `d_model` width.

**Finishing.** `fc2`'s output is a **partial sum**: the contraction dimension is
`ffn`, which is TP-sharded, so this rank only summed over its own 8 of the 16
columns. One all-reduce completes it for the whole bank, where the loop posted
one per expert. Only then is `fc2`'s bias broadcast in, for the reason in the
next section.

The `(8, 8)` result goes back to `combine`, which weights each row by its router
probability and scatter-adds it to its source token, so `t1` ends up with
`p₁,₀ · row₁ + p₁,₁ · row₃` and the layer returns `(4, 8)`.

### Five details that are easy to get wrong

**The bias.** `grouped_mm` advertises a `bias` argument but rejects it
(*"Bias tensor provided, but it is not supported yet"*). Our biases are also
*per-expert*, which is not what that argument would mean anyway. So we gather one
bias row per token, deriving each row's owning expert on-device with a
`searchsorted` over `offs` — which is also correct for experts that received
zero tokens.

**The bias gather's *backward*.** This one cost more than everything grouped
GEMM saved, and it is worth dwelling on because nothing about the forward hints
at it. `bias[row_expert]` is a plain gather, and autograd infers the obvious
reverse: an accumulating scatter. It picks `indexing_backward_kernel`, which
sorts the indices before reducing — a sensible choice for an arbitrary index,
and a terrible one here, where `num_rows / num_experts` ≈ 8192 rows all land on
the same slot. A batch-128 profile showed it running 8 times per step for
**114 ms, 55% of the step's entire GPU time**, which made `--moe-grouped-gemm`
*slower* end-to-end (283k tok/s) than the Python loop it replaced (476k tok/s).

But `row_expert` is not arbitrary: the dispatcher sorted the tokens by expert,
so it is **non-decreasing** and the run boundaries are already sitting in `offs`.
That makes the forward a segment broadcast and the backward a segment sum — one
linear pass, no sort, no atomic contention. A three-line
`torch.autograd.Function` ([`_SegmentBroadcast`](model/moe/experts.py)) says so:

```python
@staticmethod
def backward(ctx, grad_out):
    row_expert, offs = ctx.saved_tensors
    summed = segment_sum(grad_out, row_expert, offs, ctx.num_experts,
                         backend=ctx.backend)
    return summed.to(grad_out.dtype), None, None, None
```

7.7x faster at 65536 rows, and the gap widens with batch size because
`indexing_backward`'s cost tracks the duplicate count. Accumulating in fp32 is a
free bonus — summing thousands of bf16 values in bf16 had left the bias gradient
~19% off a float64 reference, and this lands within 0.3%.

The general lesson: a cheap forward can hide an expensive backward, and the
NVTX range will not show it, because the launch is cheap either way.

**Which segment sum.** [`model/moe/segment_sum.py`](model/moe/segment_sum.py)
holds three, chosen with `--moe-segment-sum-backend`. `torch` is
`torch.segment_reduce`; it parallelises over *output* elements, of which there
are only `num_experts * d_model`, so it streams at a flat 35 GB/s on hardware
that can do 3350. The two Triton kernels parallelise over rows instead and run
~39x faster — end to end, 573k → 701k tok/s. The default is `triton_split`,
which is bitwise reproducible where `triton_atomic` is marginally quicker but
not; both fall back to `torch` on CPU, on a build without Triton, or anywhere
the grouped GEMM itself falls back.
[Optimization 2](optimization2-TritonKernelSegmentBroadcast.md) derives both
kernels from scratch.

**Where `fc2`'s bias goes.** It is **replicated** across the TP group, so it
must be added *after* the all-reduce, exactly as `RowParallelLinear` does.
Adding it before would scale it by `tp`.

**Autocast does not apply.** Unlike `F.linear`, `grouped_mm` is not registered
with autocast and accepts only bfloat16 (on SM ≥ 80). It will not cast for us,
so `GroupedExperts` resolves the autocast dtype itself and casts explicitly. On
CPU, on pre-Ampere GPUs, under `--no-amp`, or on a torch without `grouped_mm`,
it falls back to a per-expert loop over the same stacked weights and prints a
one-line notice — the model still trains, it just gives up the win.

**Compact inputs, not padded ones.** `grouped_mm` only writes rows below
`offs[-1]`; anything past that is left uninitialized, in the output *and* in the
input gradient it computes during backward. Here `offs[-1]` equals the row count
exactly — the dispatcher emits `num_tokens × topk` rows and every one is
routed — so the input is compact and there is no tail to worry about. A
capacity-padded dispatcher (which is what expert parallelism will bring) would
have to mask those rows before consuming them.

### Checking it

The swap is only a performance change if both paths compute the same function,
so [`tools/check_grouped_experts.py`](tools/check_grouped_experts.py) builds
both from one seed — the stacked weights come out bit-identical to the
per-expert ones — and compares them against an **fp32 sequential reference**
rather than against each other, since both fast paths run in bf16 and last-bit
disagreement is expected. The bias gradients get their own rows, because the
grouped path does not get them from a GEMM but from the segment sum above — a
different reduction, in a different accumulation dtype. It also asserts a
zero-token expert receives exactly zero gradient for *all three* of its tensors
(the empty segment is the case a segment sum is most likely to get wrong), and
times the two.

```bash
python -m tools.check_grouped_experts                       # math only
torchrun --standalone --nproc-per-node 2 \
    -m tools.check_grouped_experts --tensor-model-parallel-size 2   # + collectives
```

On 4×H100 with `tp=2`, 8 experts, 65536 routed rows:

```
[ok] stacked weights are bit-identical to the per-expert weights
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

Grouped is no further from fp32 than sequential is, so this is a pure
performance change. End to end at batch 128 on 4×H100 the loss curves agree to
four decimals, and the bias-gather backward is the difference between a win and
a regression:

| step | sequential | grouped (raw gather) | grouped |
| --- | --- | --- | --- |
| 4 | 11.0009 | 11.0008 | 11.0008 |
| 8 | 10.8044 | 10.8043 | 10.8044 |
| 12 | 10.4968 | 10.4966 | 10.4967 |
| 16 | 10.1951 | 10.1951 | 10.1951 |
| **throughput** | **476k tok/s** | **283k tok/s** | **586k tok/s** |

> **Note.** The stacked layout changes state-dict keys
> (`experts.local_experts.3.fc1.weight` becomes a slice of `experts.fc1_weight`),
> so checkpoints are not interchangeable between the two modes. It also means one
> module now holds column-parallel, row-parallel, *and* replicated tensors at
> once, which the startup consistency check in
> [`train/distributed.py`](train/distributed.py) used to infer from the module
> type — so the TP shards now carry a `tensor_model_parallel` marker and the
> check honours it.

---

## Part 7 — How to run

```bash
pip install -r requirements.txt
```

### MoE + tensor + sequence parallelism (the new path)

`--sequence-parallel` requires `--tensor-model-parallel-size > 1`, and `--seq-len`
must be divisible by the TP size (so the sequence shards evenly). On a 4-GPU node
with `tp = 2` this gives `tp = 2 × dp = 2`:

```bash
torchrun --standalone --nproc_per_node=4 -m train.train \
    --tensor-model-parallel-size 2 --sequence-parallel \
    --num-moe-experts 8 --moe-router-topk 2 --dropout 0.0 \
    --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
    --num-steps 500 --batch-size 8 --seq-len 256 \
    --moe-grouped-gemm
```

Drop `--moe-grouped-gemm` to get the sequential per-expert loop back; the two
train the same model, so it is a fair A/B for a profile. Everything from chapter
5 still works too — drop `--sequence-parallel` for plain TP, add
`--pipeline-model-parallel-size` for pipelines, omit `--num-moe-experts` for a
dense model.

The startup banner tells you which expert path is live:

```
MoE: 8 experts, top-2, every 1 layer(s), aux_loss_coeff=0.01, experts=grouped GEMM
```

### The fastest configuration

With every optimization on, forward and backward run as one CUDA graph
([Optimization 5](optimization5-CudaGraphs.md)). The graph needs grouped GEMM,
compiled routing, dropout 0, and a gradient sync that does not fire from
autograd hooks:

```bash
torchrun --standalone --nproc_per_node=4 -m train.train \
    --tensor-model-parallel-size 2 --sequence-parallel \
    --num-moe-experts 8 --moe-router-topk 2 --dropout 0.0 \
    --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
    --num-steps 500 --batch-size 8 --seq-len 256 \
    --moe-grouped-gemm --moe-compile-routing \
    --grad-sync-impl coalesced --fused-optimizer --cuda-graph
```

**Key flags**

| Flag | Meaning | Default |
| --- | --- | --- |
| `--sequence-parallel` | shard activations along sequence inside each TP group (needs TP > 1) | off |
| `--num-moe-experts` | experts per MoE layer (omit ⇒ dense model) | `None` |
| `--moe-router-topk` | experts each token is routed to | `2` |
| `--moe-ffn-hidden-size` | per-expert FFN width | `--d-ff` |
| `--moe-router-score-function` | `softmax` or `sigmoid` | `softmax` |
| `--moe-aux-loss-coeff` | load-balancing loss weight (`0` disables) | `1e-2` |
| `--moe-layer-freq` | `1`=all layers MoE; `N`=every Nth | `1` |
| `--moe-grouped-gemm` | run the expert bank as two grouped GEMMs instead of a Python loop ([Part 6](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels)) | off |
| `--moe-segment-sum-backend` | `torch`, `triton_split` or `triton_atomic` for the per-expert bias gradient ([Optimization 2](optimization2-TritonKernelSegmentBroadcast.md)) | `triton_split` |
| `--grad-sync-impl` | how the data-parallel gradient all-reduce is issued: `serial`, `coalesced`, `bucketed`, `bucketed-views`, `overlapped`, `fused` ([Optimization 3](optimization3-GradientSync.md)) | `serial` |
| `--fused-optimizer` | AdamW's fused CUDA kernel instead of the foreach path ([Optimization 3](optimization3-GradientSync.md)) | off |
| `--moe-compile-routing` | `torch.compile` the router, routing sync and dispatch/combine ([Optimization 4](optimization4-CompiledRouting.md)) | off |
| `--cuda-graph` | capture forward + loss + backward as one CUDA graph and replay it every step ([Optimization 5](optimization5-CudaGraphs.md)) | off |
| `--cuda-graph-warmup-steps` | eager steps before the capture | `3` |

### On the cluster

Use the [`cog`](cli-guide.md) CLI to run on Slurm. These nodes have 4 GPUs each,
so request a full node and launch through the environment's Python:

```bash
cog submit --repo "$(pwd)" --run-name ch6-sp-moe \
  --command '"$VIRTUAL_ENV/bin/python" -m torch.distributed.run --standalone --nproc-per-node 4 \
      -m train.train --tensor-model-parallel-size 2 --sequence-parallel \
      --num-moe-experts 8 --moe-router-topk 2 --dropout 0.0 \
      --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
      --num-steps 40 --batch-size 8 --seq-len 256 --log-every 10' \
  --gpus 4 --nodes 1 --ntasks-per-node 1 --time 00:20:00 --partition batch
```

A healthy run: the loss falls from ≈ `ln(vocab)` and the logged `aux` metric
stays near **1.0** (balanced routing) — identical behavior to the non-SP MoE,
which is the point.

---

## Roadmap for this chapter

This chapter (`MOE-GroupedGEMM-SP-EP`) layers three features onto chapter 5's
MoE. They are being added one at a time:

- **Sequence parallelism (SP)** — ✅ *done*. The all-gather dispatcher in
  [Parts 1–5](#part-2--the-fix-the-all-gather-dispatcher).
- **Grouped GEMM** — ✅ *done*. The stacked-weight expert bank in
  [Part 6](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels), behind
  `--moe-grouped-gemm`.
- **Expert parallelism (EP)** — shard the experts themselves across GPUs and
  exchange tokens with an All-to-All. This is the version that actually reduces
  expert compute per rank (unlike the all-gather dispatcher, which replicates
  it). Note that EP's capacity-padded dispatch is where the `offs[-1]` masking
  caveat in Part 6 starts to matter.

Reference implementation: [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
(`megatron/core/transformer/moe/{moe_layer,token_dispatcher,experts}.py`).
