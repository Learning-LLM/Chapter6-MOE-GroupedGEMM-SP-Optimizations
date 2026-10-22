# Optimization 4 — Compiled routing: fusing the router, routing sync and dispatch/combine

Everything in an MoE layer except the experts is small: the router, the
tensor-parallel routing sync, and the dispatch/combine permutation all work on
`(tokens, num_experts)`-sized tensors. On this model they still launch **58
kernels per MoE layer** in the forward pass alone, and the aux loss by itself is
14 of them. Each of those kernels costs a fixed CPU overhead to launch whether it
touches 8 numbers or 8 million.

This optimisation adds `--moe-compile-routing`, which runs those four stages
through `torch.compile`. Inductor fuses each stage's chain of tiny ops — forward
and backward — into a handful of generated kernels. Along the way it also
removes a CPU–GPU synchronisation hidden inside `combine` that, in the trace,
blocked the CPU for 654 µs per layer.

The math does not change. With the flag off, the code path is exactly what it
was before.

---

## Contents

1. [The problem: many tiny kernels](#1-the-problem-many-tiny-kernels)
2. [Fusion and compilation in general](#2-fusion-and-compilation-in-general)
3. [How it is implemented here](#3-how-it-is-implemented-here)
4. [Nuances](#4-nuances)
5. [Performance](#5-performance)
7. [Tools](#6-tools)

---

## 1. The problem: many tiny kernels

The MoE layer runs:

```
hidden ─► router ─► routing-sync ─► dispatch ─► experts ─► combine ─► output
```

From the baseline nsys capture (`steps_3_to_6_grad_sync_overlapped`, batch 8,
steps 3–6, rank 0), here are the forward-pass totals per step, summed over the
four MoE layers:

| NVTX range | CPU ms | kernels | GPU ms |
| --- | --- | --- | --- |
| `router` | 2.86 | 108 | 1.01 |
| — of which `aux-loss` | 1.43 | 56 | 0.45 |
| `routing-sync` | 1.05 | 24 | 0.11 |
| `dispatch` | 1.06 | 52 | 0.59 |
| `combine` | 4.21 | 48 | 1.28 |
| **router → combine** | **9.2** | **232** | **3.0** |

Most of those 232 kernels are `elementwise_kernel`, `reduce_kernel` and small
CUB kernels: one kernel per PyTorch op, each launched on a tensor too small to
keep the GPU busy. In these ranges the CPU spends about three times as long as
the GPU does.

CPU time on its own, though, only shows that Python is busy. It does not show
that the GPU is *waiting*. To see that, look at the delay between each launch
call and the start of its kernel:

| range | median wait from launch to kernel start |
| --- | --- |
| `router` | 642 µs |
| `routing-sync` | 339 µs |
| `dispatch` | 171 µs |
| `combine` | **2 µs** |

In `router` the GPU is still ~0.6 ms behind, finishing attention, so the CPU
overhead there is mostly hidden. `combine` is different. Here is step 4, layer 3:

```
cudaLaunchKernel     elementwise_kernel        wait 691 us
cudaLaunchKernel     elementwise_kernel        wait 682 us
cudaLaunchKernel     DeviceReduceKernel        wait 661 us
cudaLaunchKernel     DeviceReduceSingleTile    wait 659 us
cudaMemcpyAsync      (4 bytes, device → host)
cudaStreamSynchronize                          CPU blocked 654 us
cudaLaunchKernel     DeviceCompactInitKernel   wait   2 us
cudaLaunchKernel     DeviceSelectSweepKernel   wait   2 us
...                                            wait   2 us
```

The `DeviceReduce` → 4-byte copy → `cudaStreamSynchronize` sequence comes from
`masked_select` in `unpermute`: it has to know on the CPU how many elements it
will return. The sync drains the GPU's whole queue, and every launch after it
is exposed: the GPU idles while Python issues the next op. [Section
4.3](#43-why-permute_indexed-exists) explains how the compiled path removes it.

---

## 2. Fusion and compilation in general

### 2.1 What eager mode costs

In eager mode, every PyTorch op is a separate kernel. `y = torch.exp(x) * 2 + 1`
is three launches. Each one reads its input from GPU memory and writes a
temporary result back, so the next kernel can read it again. Each launch also
costs about 5–20 µs of CPU time for Python dispatch, autograd bookkeeping and the
CUDA launch call.

For large tensors this is noise, because the math dominates. For tensors shaped
`(4096, 8)` the overhead *is* the cost.

### 2.2 Fusion

Fusing means emitting one kernel for the whole chain: `y[i] = exp(x[i]) * 2 + 1`.
The input is read once and the output written once; the intermediates live in
registers. That gives one launch instead of three, and a third of the memory
traffic.

### 2.3 What `torch.compile` does

| stage | role |
| --- | --- |
| **Dynamo** | Runs your Python function and records its tensor ops into an FX graph. |
| **AOTAutograd** | Derives the backward graph ahead of time, so the backward is fused too. |
| **Inductor** | Groups ops that can share a kernel and generates Triton code for each group. Matmuls stay on cuBLAS and sorts on CUB. |

A few terms that come up below:

- **Guards.** The compiled code is only valid for what it was traced with: input
  shapes, dtypes, and the values of Python arguments like `topk`. Every call
  checks these guards; if one fails, PyTorch recompiles.
- **Graph break.** When Dynamo meets something it cannot capture, it ends the
  graph, runs that thing in eager mode, and starts a new graph after it.
  Typical causes are a collective, a Python side effect, a `.item()` or
  `.tolist()`, or an op whose output *size* depends on the data.
- **`fullgraph=True`.** Turns any graph break into an error. That guarantees you
  got the single fused graph you wanted, not a dozen small ones with eager code
  in between.

### 2.4 A small example

```python
def z_loss(logits, coeff):
    return torch.mean(torch.square(torch.logsumexp(logits, dim=-1))) * coeff

z_loss_c = torch.compile(z_loss, fullgraph=True)
loss = z_loss_c(logits, 1e-3)   # first call traces and compiles (seconds)
loss = z_loss_c(logits, 1e-3)   # later calls run the fused kernel(s)
loss.backward()                 # the backward is fused as well
```

In eager mode, `logsumexp` alone is several kernels (max, subtract, exp, sum,
log, add), followed by square, mean and multiply. Compiled, each row's
max / sum-of-exp / log / square / accumulate happens in a single pass. To read
the generated code, set `TORCH_LOGS=output_code`.

### 2.5 When to compile, and when not to

Compile when a region is **launch-bound**. In a trace, that region shows:

- many kernels, mostly `elementwise_kernel` / `reduce_kernel`;
- CPU time well above the GPU time of its kernels;
- short waits between launch and kernel start, or gaps between kernels on
  the GPU timeline. This is the check that matters: it shows the GPU is
  actually waiting.

The advantages are fewer launches (less CPU time), less memory traffic (temporaries stay in
registers), a fused backward, and no hand-written kernels to maintain.

Compiling buys little or nothing when:

- the region is **GPU-bound** — big matmuls, attention, a slow scatter — and
  the GPU already has a queue of work, so CPU time is hidden anyway;
- the work is **already one library kernel** (cuBLAS, cuDNN, NCCL);
- shapes **change every step**, so guards keep failing and the code keeps
  recompiling;
- the code is full of side effects you cannot move out of the graph.

The costs are compile time on the first call (a few seconds per graph),
recompiles when shapes or flags change, and harder debugging inside the
generated code.

---

## 3. How it is implemented here

The flag is `--moe-compile-routing`, stored as `TransformerConfig.moe_compile_routing`
(default off). Each stage is restated as a **pure function** in
`model/moe/moe_utils.py` — tensors in, tensors out, no side effects — and compiled
with `fullgraph=True`:

```367:371:model/moe/moe_utils.py
compiled_route = torch.compile(route, fullgraph=True)
compiled_pack_routing = torch.compile(pack_routing, fullgraph=True)
compiled_unpack_routing = torch.compile(unpack_routing, fullgraph=True)
compiled_permute_indexed = torch.compile(permute_indexed, fullgraph=True)
compiled_unpermute_indexed = torch.compile(unpermute_indexed, fullgraph=True)
```

| stage | compiled function | called from | stays in eager |
| --- | --- | --- | --- |
| router | `route` — gate matmul, top-k, scoring, aux loss, z-loss | `TopKRouter._forward_compiled` | aux-loss logging, `MoEAuxLossAutoScaler` |
| routing sync | `pack_routing` / `unpack_routing` | `MoELayer._sync_routing_across_tp` | the `dist.broadcast` |
| dispatch | `permute_indexed` — sort, gather tokens, gather combine weights, per-expert counts | `MoETokenDispatcher.dispatch` | — |
| combine | `unpermute_indexed` — weight and scatter-add back | `MoETokenDispatcher.combine` | — |

`torch.compile` is lazy: building these wrappers at import time costs nothing,
and nothing is traced until the first call. With the flag off they are never
called.

---

## 4. Nuances

### 4.1 `probs + (probs_src - probs).detach()`

```320:327:model/moe/moe_utils.py
def unpack_routing(
    probs: torch.Tensor, packed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Take the broadcast routing, keeping the gradient on this rank's ``probs``."""
    num_experts = probs.shape[1]
    probs_src = packed[:, :num_experts]
    routing_map = packed[:, num_experts:].bool()
    return probs + (probs_src - probs).detach(), routing_map
```

**Why there is a sync at all.** Every tensor-parallel rank routes the same tokens
with the same gate weights, so in exact arithmetic they would agree. On real
GPUs, bf16 kernels can differ in the last bit, and one near-tie in top-k can
send a token to a different expert on one rank. The per-expert token counts then
disagree, the experts' row-parallel all-reduces are posted with mismatched
sizes, and NCCL hangs. So rank 0's routing is broadcast and every rank uses it.

**Why not just use `probs_src`.** It came out of `dist.broadcast`, so it has no
autograd history. A rank that combined with `probs_src` directly would send no
combine-weight gradient back to its own router.

**What the expression does.** We want rank 0's *value* with this rank's
*gradient*. Let `out = probs + (probs_src - probs).detach()`:

- **Forward.** `.detach()` does not change values, so
  \( \text{out} = \text{probs} + \text{probs\_src} - \text{probs} = \text{probs\_src} \).
  If this rank computed `0.6001` and rank 0 sent `0.6`, then
  `out = 0.6001 + (0.6 − 0.6001) = 0.6`.
- **Backward.** To autograd the bracket is a constant, so
  \( \partial\,\text{out} / \partial\,\text{probs} = 1 \). The gradient reaching
  `out` flows unchanged into this rank's `probs`, its logits and its gate weight.
  The replicas have identical gate weights and near-identical gradients, so the
  routers stay in step.

This is the **straight-through** trick: use one value in the forward, and pass the gradient through
as if the op were the identity. The eager path uses the same line (`moe_layer.py`,
line 105).

**A subtlety.** In floating point, `probs + (probs_src - probs)` can differ from
`probs_src` by one ulp on ranks other than rank 0. That is harmless here: the
discrete decision is carried exactly by `routing_map`, and a 1-ulp difference in
a combine weight does not matter. If you ever need it exact, use
`probs_src + (probs - probs.detach())`. It gives the same gradient, and its value is exactly
`probs_src`, because `x − x` is exactly zero.

**Packing.** In eager mode, the mask (cast to int) and the probs are broadcast
separately. The compiled path packs both into a single `(T, 2E)` fp32 buffer: the
mask stored as 0.0/1.0, which is exact. That is one broadcast instead of two,
with a fused kernel on each side:

```90:95:model/moe/moe_layer.py
        if self.config.moe_compile_routing:
            # Mask and probs travel in one buffer: one broadcast, and the
            # pack/unpack each fuse into a single kernel.
            packed = compiled_pack_routing(probs, routing_map)
            dist.broadcast(packed, src=src, group=group)
            return compiled_unpack_routing(probs, packed)
```

### 4.2 Why not just compile `TopKRouter.forward`

`route()` computes the same thing as the eager `forward`. It is not a second
implementation of the math: both call the same helpers
(`topk_routing_with_score_function`, `compute_aux_loss_scores`,
`switch_load_balancing_loss_func`, `z_loss_func`). What is duplicated is the
~25 lines of glue between them. The glue had to be rewritten because the eager
`forward` has four things a `fullgraph=True` trace cannot take:

```118:133:model/moe/router.py
        if self.config.moe_compile_routing:
            return self._forward_compiled(x)
        with nvtx_range("gating"):
            logits = self.gating(x)
        with nvtx_range("z-loss"):
            logits = self._apply_z_loss(logits)
        with nvtx_range("topk"):
            probs, routing_map = topk_routing_with_score_function(
                logits,
                self.topk,
                use_pre_softmax=self.use_pre_softmax,
                score_function=self.score_function,
            )
        with nvtx_range("aux-loss"):
            probs = self._apply_aux_loss(probs, logits, routing_map)
        return probs, routing_map
```

1. **NVTX ranges.** `nvtx_range` calls `torch.cuda.nvtx.range_push`/`range_pop`,
   which Dynamo does not trace. Each range would be a graph break.
2. **Logging.** `save_aux_loss_for_logging` appends to a module-level Python
   list. That is a side effect on global state.
3. **`MoEAuxLossAutoScaler`.** This custom autograd function's backward reads a
   class attribute that the trainer changes at run time (shown below the list).
   It is `1/num_microbatches` under pipeline parallelism and the GradScaler
   scale under fp16. If that read were compiled into the backward graph, it is
   not obvious that a later `set_loss_scale` would take effect rather than the
   graph keeping a stale value. If it went wrong, the aux-loss gradient would be
   silently mis-scaled, with no error. Keeping the autoscaler in eager mode removes
   the question.
4. **`self.training` branches.** These are traceable, but they add guards and
   recompiles. `route()` takes the loss coefficients as arguments instead; pass 0
   to disable a loss.

The autoscaler's backward and the setter the trainer calls:

```173:182:model/moe/moe_utils.py
    def backward(ctx, grad_output: torch.Tensor):
        (aux_loss,) = ctx.saved_tensors
        if MoEAuxLossAutoScaler.main_loss_backward_scale is None:
            MoEAuxLossAutoScaler.main_loss_backward_scale = torch.ones(1, device=aux_loss.device)
        scaled_aux_loss_grad = torch.ones_like(aux_loss) * MoEAuxLossAutoScaler.main_loss_backward_scale
        return grad_output, scaled_aux_loss_grad

    @staticmethod
    def set_loss_scale(scale: torch.Tensor) -> None:
        MoEAuxLossAutoScaler.main_loss_backward_scale = scale
```

So the router is split into a **pure core** that gets compiled and a **thin
eager wrapper** that handles the side effects:

```92:110:model/moe/router.py
    def _forward_compiled(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Same routing as the eager path, traced into one fused graph."""
        aux_coeff = self.aux_loss_coeff if self.training else 0.0
        z_coeff = (self.z_loss_coeff or 0.0) if self.training else 0.0
        with nvtx_range("route-compiled"):
            probs, routing_map, side_loss, aux_loss_unscaled = compiled_route(
                x,
                self.weight,
                self.topk,
                self.score_function,
                self.use_pre_softmax,
                aux_coeff,
                z_coeff,
            )
        if aux_loss_unscaled is not None:
            save_aux_loss_for_logging(aux_loss_unscaled)
        if side_loss is not None:
            probs = MoEAuxLossAutoScaler.apply(probs, side_loss)
        return probs, routing_map
```

Two small changes fall out of that split:

- **One autoscaler instead of two.** In eager mode the z-loss attaches to `logits`
  and the aux loss to `probs`. `route()` returns their sum as `side_loss`, and the
  sum attaches once to `probs`. The gradient is identical, because both losses
  reach the gate only through `logits`, and the autoscaler gives each term of the
  sum the same scale.
- **The logged value is computed inside the graph.** `aux_loss / coeff` is one
  more output of the fused kernel, not a separate eager division.

The eager `forward` was left untouched, as the flag-off reference. It could call
`route()` too, with the flag only choosing `route` or `compiled_route`. That would
leave a single implementation. Its NVTX sub-ranges can be kept by putting them
inside `route()` under `if not torch.compiler.is_compiling():`.
`is_compiling()` returns `True` while Dynamo traces, so the ranges are left out
of the compiled graph but still run in eager mode. That is a reasonable follow-up.

### 4.3 Why `permute_indexed` exists

Unlike `route()`, this one is a real rewrite rather than a transcription.
`permute` sorts the expert-major mask and keeps only the token index of each
sorted slot; the expert index is thrown away by the `%`:

```206:210:model/moe/moe_utils.py
    routing_map = routing_map.bool().T.contiguous()
    token_indices = torch.argsort(routing_map.reshape(-1).int(), descending=True, stable=True)
    sorted_indices = (token_indices[:num_out_tokens] % num_tokens).contiguous()
    permuted_tokens = tokens.index_select(0, sorted_indices)
    return permuted_tokens, sorted_indices
```

`unpermute` then recovers each row's combine weight with `masked_select`:

```234:234:model/moe/moe_utils.py
    permuted_probs = probs.T.contiguous().masked_select(routing_map.T.contiguous())
```

`masked_select`'s output length is the number of `True`s, which only the GPU
knows. That is the count → device-to-host copy → `cudaStreamSynchronize` from
[section 1](#1-the-problem-many-tiny-kernels). For the compiler it is a
data-dependent shape, so `fullgraph=True` rejects it.

`permute_indexed` keeps the sorted flat index. Each position encodes both
coordinates, so the weights become a fixed-size gather:

```344:349:model/moe/moe_utils.py
    flat = torch.argsort(
        routing_map.bool().T.reshape(-1).int(), descending=True, stable=True
    )[:num_out_tokens]
    sorted_indices = flat % num_tokens
    permuted_probs = probs[sorted_indices, flat // num_tokens]
    permuted_tokens = tokens.index_select(0, sorted_indices)
```

**A worked example.** Take 2 tokens, 3 experts and top-2, with token 0 routed to
experts {0, 2} and token 1 to {0, 1}.

- The expert-major mask, flattened, is `[1,1 | 0,1 | 1,0]`.
- The stable descending argsort is `[0, 1, 3, 4, 2, 5]`. The first 4 are
  `flat = [0, 1, 3, 4]`.
- `flat % 2 = [0, 1, 1, 0]` gives the tokens.
- `flat // 2 = [0, 0, 1, 2]` gives the experts.

So the weights are `p[0,0], p[1,0], p[1,1], p[0,2]`. `masked_select` walks the
same mask in the same row-major order and returns exactly those four.

**Why that equivalence always holds.** Every token selects exactly `topk` distinct experts, because
the mask is built by scattering top-k indices. So there are exactly
`num_out_tokens` `True`s; they all sort ahead of the `False`s; and the stable sort
keeps them in row-major order. The CPU test confirmed `permuted_tokens`,
`sorted_indices` and `permuted_probs` are bitwise equal to the eager path.

The weights are computed in `dispatch` and kept on the dispatcher, so `combine`
becomes one multiply and an `index_add`:

```353:362:model/moe/moe_utils.py
def unpermute_indexed(
    permuted_tokens: torch.Tensor,
    permuted_probs: torch.Tensor,
    sorted_indices: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """:func:`unpermute` with the combine weights already in permuted order."""
    weighted = permuted_tokens * permuted_probs.unsqueeze(-1).type_as(permuted_tokens)
    output = weighted.new_zeros(num_tokens, weighted.shape[1])
    return output.index_add(0, sorted_indices, weighted)
```

`tokens_per_expert = routing_map.sum(0)` also moved into `permute_indexed`, so it
fuses with the rest of the graph.

Removing the sync does not depend on compilation. The eager path would lose it
too if it used the indexed functions, and that is the natural next step after
the router unification in 4.2.

### 4.4 Smaller points

- **Not everything fuses.** The gate matmul still goes to cuBLAS, the `argsort`
  to CUB's radix sort, and the broadcast to NCCL. Inductor fuses the small ops
  *around* them, so expect "a handful" of kernels per stage, not one.
- **Recompiles.** Graphs are specialised on shapes and on the Python arguments
  (`topk`, `score_function`, and whether each loss coefficient is zero).
  Switching between train and eval toggles the coefficients and compiles a second graph
  once. A different token count — for example a different eval batch size —
  triggers a recompile; after that, PyTorch's automatic dynamic-shape handling
  takes over.
- **First-step cost.** Each of the five graphs compiles on its first call, which
  adds a few seconds to step 1. Throughput measurements should skip the first
  logging window.
- **`index_add` vs `scatter_add_`.** They compute the same thing. Both accumulate with
  atomics on the GPU, so summation order, and therefore the last bit, is as
  nondeterministic as it was before.
- **Autocast.** `route()` casts to fp32 exactly as `gating()` did. Dynamo records
  the active autocast state, so the compiled gate sees the same precision as
  the eager one.
- **Eval.** With both coefficients 0, `route()` returns `None` for the losses and
  the wrapper skips logging and the autoscaler, the same as `if self.training` in
  eager mode.


---

## 5. Performance

All numbers below come from one 4× H100 80GB node (`pytorch-26.04` container,
torch 2.14.0+cu130). The training runs use the same setup as the earlier
reports: TP=2, SP, DP=2, 8 experts, top-2, 4 layers, d_model 512, seq 256,
grouped GEMM, z-loss 1e-3.


### 5.1 Throughput (unprofiled)

40-step runs, logging every 4 steps. The table averages the six windows from
step 16 to step 36. Step 40 is left out because it dips in both modes (to 560k
eager and 598k compiled at batch 128). Global tokens per step are
`batch × 256 × DP 2`.

| batch | eager tok/s | compiled tok/s | change | eager step ms | compiled step ms | saved per step |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 134,142 | 143,454 | **+6.9%** | 30.5 | 28.6 | 2.0 ms |
| 128 | 686,581 | 712,237 | **+3.7%** | 95.5 | 92.0 | 3.4 ms |

Window-to-window spread is about ±1.5k tok/s at batch 8 and about ±3k at batch
128. Both gains are well outside that spread. Peak memory is unchanged: 2160 MiB
at batch 8 and 22.8 GiB at batch 128 in both modes.

---

## 6. Tools

| what | how |
| --- | --- |
| correctness and kernel count | `python -m tools.check_compiled_routing [--score-function sigmoid --topk 3 --z-loss-coeff 0]` |
| correctness + throughput A/B (batch 8 and 128) | `sbatch check_compile_routing.sbatch` |
| nsys A/B capture (steps 3–6, rank 0) | `sbatch profile_compile_routing.sbatch` |
| CPU / kernels / GPU time per NVTX range | `python3 runs/ch6-interactive/analysis/range_cost.py <export.sqlite> [ranges...]` |
| every launch in one range, with its wait and any syncs | `python3 runs/ch6-interactive/analysis/range_detail.py <export.sqlite> <step> <layer> [ranges...]` |

How to read a trace for this kind of problem:

1. Take the NVTX range's CPU duration, the kernels launched inside it, and their
   total GPU time. High kernel count with CPU ≫ GPU means a fusion candidate.
2. Check whether the GPU is waiting. Look at the gap from each launch call to its kernel's start:
   - a few µs means the GPU is starved, and launches cost real time;
   - hundreds of µs means the GPU has a backlog, and CPU time is hidden.
3. Look for `cudaStreamSynchronize` or tiny device-to-host memcpys on the CUDA
   API row. Each one drains the queue and exposes every launch after it. Usual
   causes are `.item()`, `.tolist()`, `nonzero` and `masked_select`.
4. Filter by process: correlation IDs are only unique within one process.
