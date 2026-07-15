# Chapter 5 — Mixture of Experts (MoE)

## Contents

- [What changed vs. chapter 4](#what-changed-vs-chapter-4)
- [Part 1 — Why mixture of experts](#part-1--why-mixture-of-experts)
- [Part 2 — The anatomy of an MoE layer](#part-2--the-anatomy-of-an-moe-layer)
- [Part 3 — The router (the gate)](#part-3--the-router-the-gate)
- [Part 4 — The token dispatcher: permute / unpermute](#part-4--the-token-dispatcher-permute--unpermute)
- [Part 5 — The experts](#part-5--the-experts)
- [Part 6 — A worked example: one batch end to end](#part-6--a-worked-example-one-batch-end-to-end)
- [Part 7 — Load balancing: the auxiliary loss](#part-7--load-balancing-the-auxiliary-loss)
- [Part 8 — How MoE fits the existing parallelism](#part-8--how-moe-fits-the-existing-parallelism)
- [Part 9 — How to run](#part-9--how-to-run)
- [What we deliberately left out](#what-we-deliberately-left-out)

---

## What changed vs. chapter 4

Chapter 4 added **pipeline parallelism** on top of tensor + sequence + data
parallelism. This chapter changes the **model**, not the parallelism: it
replaces the dense feed-forward sublayer (the `MLP`) with a **mixture of
experts** — many expert MLPs plus a small **router** that sends each token to
only its top-`k` experts. Capacity (parameters) grows with the number of
experts while the **per-token FLOPs stay roughly constant**.

| Area | Chapter 4 | Chapter 5 |
| --- | --- | --- |
| Feed-forward | one dense `MLP` per block | **`MoELayer`**: router + N experts (top-k) |
| New code | — | [`model/moe/`](model/moe/) — `router`, `token_dispatcher`, `experts`, `moe_layer`, `moe_utils` |
| [`model/config.py`](model/config.py) | TP/PP/SP knobs | **+ `num_moe_experts`, `moe_router_topk`, `moe_ffn_hidden_size`, `moe_layer_freq`, aux/z-loss coeffs** |
| [`model/transformer_block.py`](model/transformer_block.py) | always `MLP` | `MLP` **or** `MoELayer`, chosen per layer |
| [`train/trainer.py`](train/trainer.py) | CE loss only | **+ MoE auxiliary load-balancing loss** (logged + back-propagated) |
| [`train/train.py`](train/train.py) | — | `--num-moe-experts`, `--moe-router-topk`, … |

Everything else — RoPE, attention, TP/SP collectives, the 1F1B pipeline
schedule, the dataset, mixed precision — is unchanged. A MoE layer is a **drop-in
replacement** for the dense MLP: same `(batch, seq, d_model)` in, same shape out.

> **Scope.** This chapter implements MoE **without expert parallelism (EP)** —
> every rank holds *all* experts. EP (sharding experts across GPUs with an
> All-to-All) is the subject of the next chapter.

---

## Part 1 — Why mixture of experts

A dense transformer spends most of its parameters (and FLOPs) in the MLP. To
make a model "know more" you make the MLP wider — but that makes **every token**
pay for **every parameter**.

MoE breaks that coupling. Instead of one big MLP, a layer holds `E` smaller
**expert** MLPs. A **router** scores the experts for each token and runs only the
**top `k`** of them (typically `k = 1` or `2`). So:

- **Parameters** scale with `E` (the model gets bigger / smarter).
- **Compute per token** scales with `k` (not `E`) — a token touches only `k`
  experts.

With `E = 8, k = 2` you get ~8× the FFN parameters at ~2× (not 8×) the FFN
compute. This is how models like Mixtral, DeepSeek-MoE, and GPT-style MoEs reach
huge parameter counts while staying affordable to run.

The price: **routing must be balanced.** If the router sends most tokens to a
handful of experts, the rest are dead weight — so MoE needs a *load-balancing
loss* ([Part 7](#part-7--load-balancing-the-auxiliary-loss)).

---

## Part 2 — The anatomy of an MoE layer

[`MoELayer`](model/moe/moe_layer.py) is four steps in a row:

```
hidden (B,S,D) ─► router ─► dispatch ─► experts ─► combine ─► output (B,S,D)
                  (gate)    (permute)   (MLPs)    (unpermute)
```

```python
tokens = hidden_states.reshape(-1, d_model)            # (B*S, D)

probs, routing_map = self.router(tokens)               # who runs, with what weight
dispatched, tokens_per_expert = self.token_dispatcher.dispatch(tokens, probs, routing_map)
expert_output = self.experts(dispatched, tokens_per_expert)
output = self.token_dispatcher.combine(expert_output)  # weighted-sum back per token

return output.reshape(B, S, D)
```

- **router** → which `k` experts each token goes to (`routing_map`) and the
  weight to combine them with (`probs`).
- **dispatch** → reorder tokens so all the tokens for expert 0 are contiguous,
  then expert 1, … so each expert is a single dense matmul.
- **experts** → run each expert MLP on its block of tokens.
- **combine** → scatter outputs back to the original token order, weighted by the
  router probabilities (a token routed to 2 experts sums their two outputs).

---

## Part 3 — The router (the gate)

[`TopKRouter`](model/moe/router.py) is a single linear "gate" plus a top-k pick:

```python
logits = x @ W_routerᵀ                  # (num_tokens, num_experts), computed in fp32
top_scores, top_idx = logits.topk(k)    # pick k experts per token
probs = softmax(top_scores)             # combine weights (sum to 1 per token)
```

It returns two `(num_tokens, num_experts)` tensors:

- **`routing_map`** — a boolean mask: `True` where a token selected an expert.
- **`probs`** — the combine weights (0 for unselected experts).

Design notes that match Megatron:

- **Routing is done in fp32** for stability, even under bf16/fp16 autocast.
- **`softmax` vs `sigmoid`** score functions, and **softmax-before-top-k** vs
  **softmax-over-the-top-k** (`--moe-router-pre-softmax`), are both supported.
- The gate weight is **replicated** across tensor-parallel ranks (it is tiny);
  only the experts are sharded.

---

## Part 4 — The token dispatcher: permute / unpermute

This is the mechanical heart of MoE. The router gives a *scattered* assignment;
the experts want *contiguous* blocks. The
[`MoETokenDispatcher`](model/moe/token_dispatcher.py) bridges the two with two
pure-tensor ops in [`moe_utils.py`](model/moe/moe_utils.py).

**`permute`** — group tokens by expert. A stable argsort of the (transposed,
flattened) routing mask lists all of expert 0's tokens first, then expert 1's,
etc. Each token routed to `k` experts appears `k` times:

```
tokens:     t0 t1 t2 t3            routing (top-1 shown for clarity)
                                   t0→E1  t1→E0  t2→E1  t3→E2
permuted (grouped by expert):  [ t1 | t0 t2 | t3 ]
tokens_per_expert:               [ 1 ,   2  , 1  ]   ◄─ split sizes for the experts
```

**`unpermute`** — the inverse. Scatter each expert's output back to its source
token, multiply by the router probability, and **sum** the `k` contributions per
token:

```python
permuted = permuted * permuted_probs        # weight each routed copy
output = zeros(num_tokens, D)
output.scatter_add_(0, sorted_indices, permuted)   # sum the k experts per token
```

`sorted_indices` (produced by `permute`) is what makes `combine` exact — it maps
every permuted row back to the token it came from. Our smoke test asserts the
round trip `permute → identity-expert → unpermute` equals
`Σ_experts prob · token`.

> In a full Megatron run, this is also where the cross-device **All-to-All**
> happens for expert parallelism. We keep it **purely local** here.

---

## Part 5 — The experts

[`Experts`](model/moe/experts.py) is just a list of `num_moe_experts`
[`ExpertMLP`](model/moe/experts.py)s, run one after another over the per-expert
chunks of the permuted tensor:

```python
counts = tokens_per_expert.tolist()
offset = 0
for expert, count in zip(self.local_experts, counts):
    chunk = permuted_tokens[offset : offset + count]
    outputs.append(expert(chunk))                 # one dense matmul per expert
    offset += count
return torch.cat(outputs, dim=0)
```

Each `ExpertMLP` is the **same** column-parallel → GELU → row-parallel MLP as the
dense model, so under tensor parallelism each expert is TP-sharded exactly like
the dense MLP was. This is Megatron's `SequentialMLP` strategy: simple and exact
(the production path additionally fuses the experts into one grouped GEMM).

An expert that receives **zero** tokens in a step still produces a (zero)
gradient — its empty chunk stays in the autograd graph — so the data-parallel
gradient all-reduce never deadlocks waiting on a missing tensor.

---

## Part 6 — A worked example: one batch end to end

The shapes are the part people trip over. Let's push a tiny batch through the
**whole** [`MoELayer.forward`](model/moe/moe_layer.py) and watch the tensors
change at every step. Concrete toy sizes:

| Symbol | Meaning | Value |
| --- | --- | --- |
| `B` | batch | `1` |
| `S` | sequence length | `4` |
| `D` | hidden size (`d_model`) | `4` |
| `E` | number of experts (`num_moe_experts`) | `3` |
| `k` | experts per token (`moe_router_topk`) | `2` |

So we have **4 tokens** (`t0…t3`), each routed to **2 of 3 experts**.

### Step 0 — flatten the input

The block hands the layer `hidden_states` of shape `(B, S, D) = (1, 4, 4)`. The
router and dispatcher only care about a flat list of tokens, so:

```python
tokens = hidden_states.reshape(-1, d_model)     # (1,4,4) -> (4, 4)
```

```
        d0   d1   d2   d3
t0    [  .    .    .    .  ]
t1    [  .    .    .    .  ]     tokens: (4, 4)  = (num_tokens, D)
t2    [  .    .    .    .  ]
t3    [  .    .    .    .  ]
```

### Step 1 — router: who runs each token?

`logits = tokens @ W_routerᵀ` gives one score per (token, expert) — shape
`(num_tokens, E) = (4, 3)`. Say they come out as:

```
        E0    E1    E2
t0   [ 2.0,  1.0,  0.1 ]
t1   [ 0.5,  2.5,  1.5 ]        logits: (4, 3)  = (num_tokens, E)
t2   [ 1.2,  0.3,  2.0 ]
t3   [ 3.0,  2.0,  0.0 ]
```

Take the **top-2** experts per row and softmax *those two* scores into combine
weights. The router returns two `(num_tokens, E) = (4, 3)` tensors — both sparse
(zeros where a token did not pick an expert):

```
routing_map (bool, who runs)        probs (combine weight, sums to 1 per row)
        E0   E1   E2                        E0      E1      E2
t0   [   1    1    0  ]              t0  [ 0.731,  0.269,  0     ]
t1   [   0    1    1  ]              t1  [ 0,      0.731,  0.269 ]
t2   [   1    0    1  ]              t2  [ 0.310,  0,      0.690 ]
t3   [   1    1    0  ]              t3  [ 0.731,  0.269,  0     ]
```

Read `t2`: it chose `E2` (logit 2.0 → weight 0.690) and `E0` (logit 1.2 →
weight 0.310).

### Step 2 — dispatch: group tokens by expert

The experts want each expert's tokens **contiguous** so each is a single matmul.
[`dispatch`](model/moe/token_dispatcher.py) first counts each expert's tokens by
summing `routing_map` down the columns:

```python
tokens_per_expert = routing_map.sum(dim=0)      # -> [3, 3, 2]   shape (E,) = (3,)
```

`E0` gets `{t0, t2, t3}`, `E1` gets `{t0, t1, t3}`, `E2` gets `{t1, t2}`. Note it
sums to `num_tokens * k = 4 * 2 = 8`.

Then [`permute`](model/moe/moe_utils.py) argsorts the (transposed) mask so all of
`E0`'s tokens come first, then `E1`'s, then `E2`'s. Because each token was picked
`k = 2` times, it appears **twice** in the result. The output
`permuted_tokens` has shape `(num_out_tokens, D) = (8, 4)`:

```
row 0:  t0   ┐
row 1:  t2   ├─ E0's block   (tokens_per_expert[0] = 3 rows)
row 2:  t3   ┘
row 3:  t0   ┐
row 4:  t1   ├─ E1's block   (tokens_per_expert[1] = 3 rows)
row 5:  t3   ┘
row 6:  t1   ┐
row 7:  t2   ┘  E2's block   (tokens_per_expert[2] = 2 rows)
```

`permute` also returns `sorted_indices = [0, 2, 3, 0, 1, 3, 1, 2]` (the source
token of each row), saved for the trip back in `combine`.

### Step 3 — experts: one dense matmul per expert

[`Experts`](model/moe/experts.py) walks the block using `tokens_per_expert` as
the split sizes — exactly the loop from [Part 5](#part-5--the-experts):

| iter | expert | slice of `permuted_tokens` | chunk shape | output shape |
| --- | --- | --- | --- | --- |
| 1 | `E0` | `rows 0:3` | `(3, 4)` | `(3, 4)` |
| 2 | `E1` | `rows 3:6` | `(3, 4)` | `(3, 4)` |
| 3 | `E2` | `rows 6:8` | `(2, 4)` | `(2, 4)` |

Each `expert(chunk)` is the ordinary column→GELU→row-parallel MLP and preserves
the row count. `torch.cat` glues them back into `expert_output` of shape
`(8, 4)` — the **same row order** as `permuted_tokens`.

### Step 4 — combine: scatter back and weight

[`combine`](model/moe/token_dispatcher.py) → [`unpermute`](model/moe/moe_utils.py)
reverses Step 2. Using `sorted_indices`, it sends each of the 8 output rows back
to the token it came from, multiplies by that token's router `probs`, and **sums**
the `k = 2` contributions per token:

```
output[t0] = 0.731·E0(t0) + 0.269·E1(t0)
output[t1] = 0.731·E1(t1) + 0.269·E2(t1)
output[t2] = 0.310·E0(t2) + 0.690·E2(t2)
output[t3] = 0.731·E0(t3) + 0.269·E1(t3)
```

Because each row's two weights came from a softmax, they sum to 1 — every token
gets a convex combination of its 2 experts. The result is `(num_tokens, D) =
(4, 4)`, reshaped back to `(B, S, D) = (1, 4, 4)` — the exact shape we started
with, so the MoE layer is a drop-in for the dense MLP.

### The whole trip, in shapes

```
hidden_states   (1, 4, 4)   (B, S, D)
  reshape                    ─►  tokens            (4, 4)   (num_tokens, D)
  router                     ─►  probs, routing_map (4, 3)  (num_tokens, E)
  dispatch (permute)         ─►  permuted_tokens   (8, 4)   (num_tokens*k, D)
                                 tokens_per_expert (3,)     (E,) = [3, 3, 2]
  experts (loop over E)      ─►  expert_output     (8, 4)   (num_tokens*k, D)
  combine (unpermute)        ─►  output            (4, 4)   (num_tokens, D)
  reshape                    ─►  output            (1, 4, 4)  (B, S, D)
```

The one shape that surprises people is `permuted_tokens`: it is **not** one row
per token but one row per **(token, expert) assignment** — `num_tokens * k` rows —
sorted so each expert's rows are contiguous. `tokens_per_expert` is just the
split sizes that tell the experts loop where each expert's block ends.

---

## Part 7 — Load balancing: the auxiliary loss

Left alone, a router **collapses**: it learns to love a few experts and starve
the rest. Those idle experts are wasted capacity. The fix is the
**Switch-Transformer load-balancing auxiliary loss**
([`switch_load_balancing_loss_func`](model/moe/moe_utils.py)) — a small extra
term that trains *only the gate*, nudging it toward an even split across
experts. The main cross-entropy loss still drives language modeling; aux loss
handles routing balance.

### The formula

For one MoE layer with `E` experts, `T` tokens in the forward pass, and top-`k`
routing:

```
L_aux = α · E · Σᵢ  fᵢ · Pᵢ
```

| Symbol | Config / code name | Meaning |
| --- | --- | --- |
| `α` | `moe_aux_loss_coeff` (default `1e-2`) | Scales how hard we push for balance |
| `E` | `num_moe_experts` | Number of experts in this layer |
| `fᵢ` | derived from `tokens_per_expert` | Fraction of **routed slots** sent to expert `i` |
| `Pᵢ` | derived from dense `scores` | Mean router **score** for expert `i` across all tokens |

**Why the product `fᵢ · Pᵢ`?** Collapse happens when *both* the discrete
routing (`fᵢ` skewed) and the soft probabilities (`Pᵢ` skewed) concentrate on
the same few experts. Multiplying them penalizes that agreement. When routing is
perfectly uniform, `fᵢ = Pᵢ = 1/E` for every expert, so the inner sum is
`E · (1/E)² = 1/E` and the whole expression (before `α`) equals **1.0** — that
is the number you want to see in the training log.

### How each term is computed

All of this runs inside [`TopKRouter._apply_aux_loss`](model/moe/router.py) on
every forward pass (training only).

**1. Dense scores `scores[t, i]`** — the aux loss uses the router's probability
mass over *all* `E` experts, not just the sparse top-`k` combine weights.
[`compute_aux_loss_scores`](model/moe/moe_utils.py) recomputes a dense
softmax (or sigmoid) over the full logit vector:

```python
scores, aux_routing_map = compute_aux_loss_scores(logits, topk, score_function)
# scores: (T, E)   — P_{t,i} for every token t and expert i
```

**2. `Pᵢ` — mean score for expert `i`**

```
Pᵢ = (1/T) · Σₜ  scores[t, i]
```

In code, `scores.sum(dim=0)` gives `T · Pᵢ` for each expert.

**3. `fᵢ` — fraction of routed slots to expert `i`**

Each token picks `k` experts, so there are `T · k` routed slots in total.
`tokens_per_expert[i]` counts how many of those slots land on expert `i` (from
the boolean routing mask):

```
fᵢ = tokens_per_expert[i] / (T · k)
```

**4. Combine into a scalar** — [`switch_load_balancing_loss_func`](model/moe/moe_utils.py)
implements the formula directly; the `topk` and `T²` factors in the code cancel
to give exactly `L_aux = α · E · Σᵢ fᵢ · Pᵢ`.

### Per layer vs aggregate

| | What happens |
| --- | --- |
| **Computation** | **Per MoE layer.** Every [`TopKRouter`](model/moe/router.py) in every [`MoELayer`](model/moe/moe_layer.py) computes its own `L_aux` from that layer's tokens. |
| **Backprop** | **Per layer, independent.** Each layer injects its own aux gradient into its own gate weights. There is no single summed aux tensor across layers. |
| **Logging** | **Mean across layers.** Each layer calls [`save_aux_loss_for_logging`](model/moe/moe_utils.py); the trainer drains the list once per step and averages: `torch.stack(aux_losses).mean()`. |
| **Which layers?** | Controlled by `moe_layer_freq` (default `1` = every block is MoE). With `moe_layer_freq = 2`, only every other transformer block is MoE and contributes an aux value. |

### How the aux loss trains the router (without touching the CE loss)

You might expect:

```python
loss = ce_loss + aux_loss   # add aux to the scalar loss?
loss.backward()
```

That would work mathematically, but this repo does something equivalent via
[`MoEAuxLossAutoScaler`](model/moe/moe_utils.py):

```python
probs = MoEAuxLossAutoScaler.apply(probs, aux_loss)   # identity in forward
```

**Forward:** `probs` is unchanged — expert outputs and CE loss see the same
values as before.

**Backward:** when `ce_loss.backward()` reaches this node, two things happen:

1. The normal CE gradient flows through `probs` into the gate (combine weights
   affect the layer output).
2. The autoscaler emits a gradient of `main_loss_backward_scale` into
   `aux_loss`, kicking off a *separate* backward through the dense scores into
   the gate.

The router therefore receives gradients from **both** CE and aux; they
accumulate on the gate weights, same as if you had written `ce_loss + aux_loss`
(with the scale set correctly).

**Why not just add it to `loss`?**

1. **Pipeline parallelism** — aux is computed inside each MoE layer on that
   pipeline stage. Because `probs` is on the path to the layer output, the aux
   gradient rides the ordinary backward through each stage. No extra cross-stage
   plumbing, no change to the 1F1B schedule.
2. **Clean logging** — `loss` and `ppl` in the trainer are pure cross-entropy.
   `aux` is a separate routing-health metric.
3. **Distributed training** — works under DP / TP / PP without gathering aux
   losses across ranks.

The trainer sets `main_loss_backward_scale` to match the gradient the main loss
starts with (`1.0` for bf16/fp32, the GradScaler scale for fp16,
`1/num_microbatches` for the pipeline path) so the injected aux gradient has the
correct magnitude.

### Reading the log line

```
step     20/500 | loss 9.87 | ppl 19387 | aux 1.04 | lr 6.0e-05 | 210,000 tok/s ...
```

| Field | Meaning |
| --- | --- |
| `loss` / `ppl` | Cross-entropy only (aux is **not** included) |
| `aux` | `L_aux / α` averaged across MoE layers — the balance metric |
| `aux ≈ 1.0` | Well-balanced routing |
| `aux ≫ 1.0` | Collapse — a few experts dominate |
| `aux ≪ 1.0` | Unusual; often a very small batch or routing edge case |

Disable aux entirely with `--moe-aux-loss-coeff 0`.

### Optional z-loss

Separate from load balancing: the **z-loss** (ST-MoE) penalizes large router
logits for numerical stability. It uses the same [`MoEAuxLossAutoScaler`](model/moe/moe_utils.py)
pattern, attached to `logits` instead of `probs`, and is controlled by
`moe_z_loss_coeff`.

---

## Part 8 — How MoE fits the existing parallelism

MoE is orthogonal to the parallelism axes from earlier chapters:

- **Data parallel (DP)** — each replica routes its own batch shard; expert and
  gate gradients average across DP like any other parameter. Every rank is seeded
  identically (`model_parallel_manual_seed`, before the model is built), so DP
  replicas start from identical weights *by construction* — the trainer only
  *verifies* this at startup (`verify_initial_parameter_consistency`) rather than
  repairing it with a broadcast.
- **Tensor parallel (TP)** — each expert MLP is TP-sharded (column/row parallel)
  just like the dense MLP; the gate is replicated. Routing must be **identical**
  across the TP group so the per-expert token counts match. The replicated params
  (embedding, norms, router gate) are drawn from the shared default RNG stream so
  they are identical across the group by construction; the trainer *verifies* this
  at startup *and* the MoE layer broadcasts the routing decision inside each layer
  (see the run section) to absorb any last-bit bf16 drift. Prefer `--dropout 0.0`
  for exact TP consistency.
- **Pipeline parallel (PP)** — MoE layers are placed by **global** layer index
  (`config.is_moe_layer`), so each stage builds experts only for the layers it
  owns. The aux-loss autoscaler means no extra cross-stage plumbing.
- **`--moe-layer-freq`** — interleave MoE and dense layers (e.g. every 2nd layer
  is MoE), a common recipe to save parameters.

> **Not supported here:** **sequence parallelism + MoE** (the experts' all-reduce
> would mix sequence shards — that needs a token all-gather dispatcher), and
> **expert parallelism**. Both come in the next chapter. The trainer raises a
> clear error if you combine `--num-moe-experts` with `--sequence-parallel`.

---

## Part 9 — How to run

```bash
cd Chapter5-MOE
pip install -r requirements.txt
```

### Single GPU

```bash
python -m train.train \
    --num-moe-experts 8 --moe-router-topk 2 \
    --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
    --num-steps 500 --batch-size 8 --seq-len 256
```

### Multi-GPU, data parallel (the natural MoE setup)

```bash
torchrun --standalone --nproc_per_node=4 -m train.train \
    --num-moe-experts 8 --moe-router-topk 2 \
    --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
    --num-steps 500 --batch-size 8 --seq-len 256
```

### MoE + tensor parallelism (experts sharded across TP)

```bash
torchrun --standalone --nproc_per_node=8 -m train.train \
    --tensor-model-parallel-size 2 \
    --num-moe-experts 8 --moe-router-topk 2 --dropout 0.0 \
    --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
    --num-steps 500 --batch-size 8 --seq-len 256
```

> **Keeping routing consistent across TP.** Each expert ends in a row-parallel
> all-reduce whose size is the number of tokens that expert received, so every TP
> rank *must* route identically — otherwise the ranks post mismatched collectives
> and NCCL deadlocks. Two things guarantee this: (1) the replicated params
> (embedding, norms, router gate) are seeded from the shared default RNG stream so
> they are identical across the TP group by construction — the trainer *verifies*
> this at startup (`verify_initial_parameter_consistency`) rather than broadcasting
> to repair it — and (2) the MoE layer broadcasts the routing decision across the
> TP group each step (a straight-through op that keeps the router trainable) to
> absorb any last-bit bf16 differences between GPUs. The RNG tracker forks a
> tp-rank-offset stream for sharded-region dropout (attention, the split `d_ff`),
> but MoE + TP still prefers `--dropout 0.0` so the activations (not just the
> routing) stay identical across ranks. Pure data/pipeline parallelism needs none
> of this.

### MoE + pipeline parallelism

```bash
torchrun --standalone --nproc_per_node=4 -m train.train \
    --pipeline-model-parallel-size 2 --num-microbatches 4 \
    --num-moe-experts 8 --moe-router-topk 2 \
    --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
    --num-steps 500 --batch-size 8 --seq-len 256
```

**Key MoE flags** (see `train/train.py` for the full list):

| Flag | Meaning | Default |
| --- | --- | --- |
| `--num-moe-experts` | experts per MoE layer (omit ⇒ dense model) | `None` |
| `--moe-router-topk` | experts each token is routed to | `2` |
| `--moe-ffn-hidden-size` | per-expert FFN width | `--d-ff` |
| `--moe-router-score-function` | `softmax` or `sigmoid` | `softmax` |
| `--moe-router-pre-softmax` | softmax over all experts before top-k | off |
| `--moe-aux-loss-coeff` | load-balancing loss weight (`0` disables) | `1e-2` |
| `--moe-z-loss-coeff` | router z-loss weight | `None` |
| `--moe-layer-freq` | `1`=all layers MoE; `N`=every Nth | `1` |

To run on the `cw-dfw` cluster, use the
[`learning-train-cluster`](.claude/skills/learning-train-cluster/SKILL.md) skill
(`cog submit … --num-moe-experts 8 …`).

What a healthy run looks like: the loss falls from ≈ `ln(vocab)` and the logged
`aux` metric stays near **1.0** (balanced routing).

---

## What we deliberately left out

These are the topics for later chapters:

- **Expert parallelism (EP)** — sharding experts across GPUs with an All-to-All
  token exchange. Our dispatcher is the local stub it slots into.
- **Sequence parallelism + MoE** — needs an all-gather (or All-to-All)
  dispatcher so experts see whole tokens.
- **Grouped GEMM** — fusing the per-expert matmuls into one kernel (we loop in
  Python for clarity).
- **Token dropping / expert capacity, shared experts, fancier routers**
  (group-limited / expert-bias routing), and **fp8** experts.

Reference implementation: [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
(`megatron/core/transformer/moe/{moe_layer,router,token_dispatcher,experts,moe_utils}.py`).
