# Chapter 6 — MoE that composes with sequence parallelism

## Contents

- [What changed vs. chapter 5](#what-changed-vs-chapter-5)
- [Part 1 — The problem: MoE and sequence parallelism disagree](#part-1--the-problem-moe-and-sequence-parallelism-disagree)
- [Part 2 — The fix: the all-gather dispatcher](#part-2--the-fix-the-all-gather-dispatcher)
- [Part 3 — A forward pass, in shapes](#part-3--a-forward-pass-in-shapes)
- [Part 4 — Getting the backward pass right](#part-4--getting-the-backward-pass-right)
- [Part 5 — Why it does not deadlock](#part-5--why-it-does-not-deadlock)
- [Part 6 — How to run](#part-6--how-to-run)
- [Roadmap for this chapter](#roadmap-for-this-chapter)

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
| [`train/train.py`](train/train.py) | guard rejecting `--sequence-parallel` with MoE | guard removed |
| Everything else (router, experts, permute/unpermute, aux loss) | — | **unchanged** |

The router, the experts, the permute/unpermute math, and the load-balancing aux
loss are all exactly as they were in chapter 5. The only new code is the pair of
collectives that wrap the layer — so this chapter is really about **one idea**:
how to feed whole tokens to experts when the activation is sharded along the
sequence.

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

## Part 6 — How to run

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
    --num-steps 500 --batch-size 8 --seq-len 256
```

Everything from chapter 5 still works — drop `--sequence-parallel` for plain TP,
add `--pipeline-model-parallel-size` for pipelines, omit `--num-moe-experts` for
a dense model.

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

- **Sequence parallelism (SP)** — ✅ *this feature*. The all-gather dispatcher
  above.
- **Expert parallelism (EP)** — shard the experts themselves across GPUs and
  exchange tokens with an All-to-All. This is the version that actually reduces
  expert compute per rank (unlike the all-gather dispatcher, which replicates it).
- **Grouped GEMM** — fuse the per-expert matmuls (currently a Python loop over
  `ExpertMLP`s) into a single batched kernel.

Reference implementation: [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
(`megatron/core/transformer/moe/{moe_layer,token_dispatcher,experts}.py`).
