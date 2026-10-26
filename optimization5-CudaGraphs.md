# Optimization 5 — CUDA graphs: one launch for the whole forward and backward

After optimizations 1–4, a training step at batch 8 still issues about **950
kernel launches**, almost all of them small. The CPU needs about 30 ms to issue
them, and the GPU needs about 10 ms to run them. For two thirds of every step,
the GPU waits for Python.

This optimisation adds `--cuda-graph`. After a few ordinary warmup steps, it
records forward, loss and backward once as a **CUDA graph**. Every later step
replays that recording with a single `cudaGraphLaunch`. Gradient sync,
clipping and the optimizer stay as they were.

| | eager | CUDA graph | change |
| --- | --- | --- | --- |
| batch 8 throughput | 175.9k tok/s | **369.6k tok/s** | **2.10x** |
| batch 128 throughput | 734.3k tok/s | 743.9k tok/s | +1.3% |
| kernel-launch calls per step | 947 | 21 + 1 graph launch | |
| loss after 40 steps | 9.0306 | 9.0306 | identical |

The math does not change. With the flag off, the code path is what it was
before, apart from one fix ([section 5.3](#53-changes-to-the-rest-of-the-code))
that removes a CPU–GPU sync in eager mode too.

---

## Contents

1. [What a CUDA graph is](#1-what-a-cuda-graph-is)
2. [A minimal example](#2-a-minimal-example)
3. [Warmup, capture, replay](#3-warmup-capture-replay)
4. [When you can and cannot use a graph](#4-when-you-can-and-cannot-use-a-graph)
5. [How it is implemented here](#5-how-it-is-implemented-here)
6. [Performance](#6-performance)
7. [Nuances](#7-nuances)
8. [Tools](#8-tools)

---

## 1. What a CUDA graph is

### 1.1 What a launch costs

In eager mode, `y = (x * 2).sin() + 1` is three kernels, and each one takes the
CPU through the same steps:

1. The Python interpreter calls into PyTorch.
2. The dispatcher picks the kernel for this dtype and device.
3. If gradients are needed, autograd records a node for backward.
4. The caching allocator finds memory for the output.
5. `cudaLaunchKernel` puts the kernel on the GPU's queue.

That is roughly 5–30 µs of CPU per op. The cost is the same whether the kernel
touches 8 numbers or 8 million.

The GPU only runs what is already on its queue. For large kernels the queue
stays full and the CPU cost is hidden. For small ones, the GPU finishes each
kernel before the CPU has queued the next, and then it idles. That is what
**launch-bound** (or CPU-bound) means. Optimization 4 attacked it by
*fusing* small ops into fewer kernels. CUDA graphs attack the same cost from
the other side: they keep the kernels and remove the per-launch CPU work.

### 1.2 Record once, replay many times

A CUDA graph is a recording of GPU work. While a stream is **capturing**, the
kernels, memcpys, memsets and NCCL collectives issued to it are not executed.
CUDA appends each one to a graph instead, with every argument frozen as it was:
grid size, scalars, and above all **memory addresses**.

`graph.replay()` then submits the whole recording in one call. Python, the
dispatcher, autograd and the allocator do not run, and neither do the per-kernel
launch calls. The GPU receives the same kernels in the same order, reading and
writing the same memory.

A spreadsheet macro is a good analogy. You record the clicks once, and the
button replays them. The macro always clicks the *same cells*. To run it on new
data you type the data into those cells; you cannot point it at a different
sheet.

That is the one idea everything else in this document follows from:

> **A graph remembers addresses, not Python variables.**

---

## 2. A minimal example

```python
import torch

x = torch.randn(1024, device="cuda")      # the graph's input slot, for good

# 1. Warmup: run the code normally a few times, on a side stream.
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        y = (x * 2).sin() + 1
torch.cuda.current_stream().wait_stream(s)

# 2. Capture: record the work. Nothing executes here.
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    y = (x * 2).sin() + 1                 # 3 kernels recorded, 0 run

# 3. Replay: new data goes into the same memory, then one launch.
for batch in data:
    x.copy_(batch)                        # same address, new values
    g.replay()                            # runs all 3 kernels
    print(y.sum())                        # y was overwritten in place
```

The classic mistake is `x = batch` instead of `x.copy_(batch)`. That only
rebinds the Python name `x` to another tensor. The graph keeps reading the old
tensor's memory, and every replay silently recomputes the first batch.

The same rule applies to outputs. `y` is not a fresh tensor after each replay.
It is the same memory, overwritten. Anything you want to keep from one replay
must be copied out before the next.

---

## 3. Warmup, capture, replay

### 3.1 Warmup

Warmup is ordinary eager execution of the code you intend to capture, a few
times, before capturing it. It is needed because many operations do one-time
setup on their first call, and that setup cannot happen inside a capture:

| first-call work | why it cannot be captured |
| --- | --- |
| `torch.compile` traces and compiles; Triton JIT-compiles a kernel | runs Python and the compiler, may benchmark candidate kernels |
| cuBLAS picks an algorithm and allocates a workspace | host-side decisions, sometimes test runs |
| NCCL creates a communicator | a rendezvous across ranks, with host syncs |
| the caching allocator grows its pool | `cudaMalloc`, which is not allowed mid-capture |

After warmup, every one of these is cached, and the next call is "just
launches", which is what a capture can record.

The PyTorch documentation asks for warmup on a **side stream**: a stream other
than the default one, kept in order with it by two `wait_stream` calls. Some
libraries set up state per stream, and keeping warmup off the default stream
avoids leaving that state attached to the stream used for capture.

### 3.2 Capture

`with torch.cuda.graph(g):` puts a stream into capture mode and makes it
current. Then your Python runs **normally**: the same control flow, the same
autograd bookkeeping, the same allocator calls. The only difference is at the
bottom: each launch is recorded rather than executed.

Three consequences:

- **Outputs hold garbage after capture.** Nothing has run yet, so you have to
  replay once to compute the step you captured.
- **Memory comes from a private pool.** Every tensor allocated during capture
  comes from a memory pool the graph owns. Those addresses stay valid, and stay
  reserved, for as long as the graph exists, because each replay writes to
  them again.
- **Python ran exactly once.** Whatever Python decided during capture is now
  part of the recording: which branch of an `if`, how many loop iterations, the
  value of every scalar passed to a kernel. Hooks, logging calls and appends to
  a list ran once and will not run again.

### 3.3 Replay

`g.replay()` makes one `cudaGraphLaunch` call. The GPU then runs every
recorded kernel against the recorded addresses. Before replaying, copy new
inputs into the input tensors. After replaying, read results from the output
tensors that existed at capture.

Replay is ordered on the current stream like any other GPU work. Eager code that
runs after `replay()` on the same stream, such as the gradient all-reduce or the
optimizer, sees the replay's results without any extra synchronisation.

---

## 4. When you can and cannot use a graph

Every rule here is a consequence of "Python ran once, addresses are frozen".

### 4.1 Things that make capture fail

- **A CPU–GPU sync.** `.item()`, `.tolist()`, `.cpu()`, printing a GPU tensor,
  `torch.cuda.synchronize()`, and `torch.tensor(..., device="cuda")` from
  ordinary (pageable) CPU memory all make the CPU wait for the GPU. During
  capture the GPU is not running anything, so CUDA refuses with *"operation not
  permitted when stream is capturing"*.
- **Output shapes that depend on the data.** `masked_select`, `nonzero` and
  boolean indexing have to learn on the CPU how many elements they will
  return, which is a sync.
- **First-call work** from [section 3.1](#31-warmup), if warmup was skipped.

### 4.2 Things that capture fine but are silently wrong

These are the dangerous ones, because nothing raises:

- **Python values are frozen.** A learning rate held as a Python float, or any
  scalar passed into a kernel, keeps its capture-time value forever.
- **Python control flow is frozen.** An `if` on a configuration value, or on
  anything else known at capture, is decided once.
- **Python side effects run once.** Autograd hooks, appends to a list, logging.
- **Replacing a tensor that a kernel reads.** If code does
  `obj.scale = torch.tensor(...)` each step, the graph keeps reading the *old*
  tensor. State a kernel reads must be updated **in place** (`fill_`, `copy_`).
- **Rebinding inputs.** `x = new_batch` instead of `x.copy_(new_batch)`.

### 4.3 Shapes are fixed

One graph is valid for one set of shapes. A different batch size, sequence
length or token count needs its own graph. Inference servers commonly capture
one graph per batch size they serve. Training with a fixed batch, as here,
needs exactly one.

### 4.4 What does work inside a graph

cuBLAS and cuDNN calls, Triton kernels, `torch.compile`'d code (after it has
compiled during warmup), autograd's backward pass, and NCCL collectives. NCCL
has one requirement: every rank captures the same sequence of collectives, so
that their replays match up. Dropout on PyTorch's default CUDA generator is
supported as well: PyTorch advances the generator's offset on each replay. What
this codebase's tensor-parallel RNG helper does is different, as
[section 5.3](#53-changes-to-the-rest-of-the-code) explains.

### 4.5 What it costs

- **Memory.** The private pool stays reserved for the graph's lifetime.
- **Capture time.** Milliseconds to seconds, paid once.
- **Profiling.** By default nsys shows one opaque `cudaGraphLaunch`. Pass
  `--cuda-graph-trace=node` to see the kernels inside it.
- **Debugging.** An error inside a replay points at the replay, not at the
  Python line that recorded the failing kernel.

### 4.6 When it pays off

A graph removes **CPU** time. It helps exactly as much as the GPU was waiting
for the CPU:

- **Worth it:** the same shapes every step, many small kernels, and a GPU that
  sits idle between them. Batch 8 here.
- **Not worth much:** a GPU that is already busy nearly all the time, because
  the CPU's launch cost was hidden behind the GPU's queue anyway. Batch 128
  here.

---

## 5. How it is implemented here

### 5.1 Why this model is capturable now

The obvious objection to graphing an MoE layer is that the per-expert token
counts change every step, so the shapes are dynamic. The textbook fix is a
fixed **expert capacity**: pad every expert to the same number of tokens and
drop the overflow.

That is not needed here. With `--moe-grouped-gemm` and `--moe-compile-routing`
together, no shape in the MoE layer depends on the routing:

- The dispatcher always emits exactly `num_tokens × topk` rows
  (`permute_indexed`).
- How those rows split across experts lives only in the device tensor `offs`.
  `grouped_mm` reads it on the GPU, so the CPU never needs the counts.
- `searchsorted(offs, arange(num_rows))` and both Triton segment-sum grids
  depend on row and column counts only.

The other MoE paths do have data-dependent shapes. Eager `unpermute` calls
`masked_select`, and the sequential `Experts` loop calls
`tokens_per_expert.tolist()`. Those are host syncs, so `--cuda-graph` refuses
to run without both flags.

### 5.2 `train/cuda_graph.py`

The graph covers **forward, loss and backward**. Everything that changes from
step to step in a way a recording cannot follow stays eager: the data loader,
the learning rate, the data-parallel gradient all-reduce, clipping and the
optimizer.

The whole implementation is one class, `GraphedForwardBackward`. The trainer
calls it once per step with that step's batch, and it decides which phase to
run:

```96:103:train/cuda_graph.py
    def __call__(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.graph is not None:
            return self._replay(input_ids, labels)
        if self._eager_steps_done < self.warmup_steps:
            self._eager_steps_done += 1
            return self._warmup(input_ids, labels)
        self._capture(input_ids, labels)
        return self._replay(input_ids, labels)
```

With the default `--cuda-graph-warmup-steps 3`, steps 1–3 are warmup, step 4 is
captured and then replayed, and every step from 5 on is a replay.

**The recorded work** is what the trainer used to do inline:

```81:94:train/cuda_graph.py
    def _forward_backward(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # cache_enabled=False: autocast's weight-cast cache is freed when the
        # context exits, which would leave the graph reading freed memory. It is
        # also off for the warmup steps so torch.compile's guards see the same
        # autocast state at capture as when it compiled, and do not recompile
        # in the middle of a capture.
        with torch.amp.autocast(
            device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled,
            cache_enabled=False,
        ):
            logits = self.model(input_ids)
            loss = self.loss_fn(logits, labels)
        loss.backward()
        return loss
```

`cache_enabled=False` matters twice. Autocast normally caches the bf16 copies
of the fp32 weights and frees them when the `with` block exits, so a recorded
kernel could read memory that has since been handed to something else. And
`torch.compile` guards on the autocast state: if warmup and capture disagreed,
it would recompile in the middle of the capture, which fails.

**Warmup** is an ordinary eager step on a side stream:

```105:119:train/cuda_graph.py
    def _warmup(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """An ordinary eager step, on the side stream the PyTorch docs prescribe.

        These steps are what makes capture possible at all: they compile the
        torch.compile'd regions and both Triton segment-sum kernels, pick the
        cuBLAS algorithms, and create the NCCL communicators. Each of those does
        something on its first call (a sync, a host-side allocation, a
        benchmark run) that is illegal inside a capture.
        """
        stream = self._side_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), nvtx_range("graph-warmup"):
            loss = self._forward_backward(input_ids, labels)
        torch.cuda.current_stream().wait_stream(stream)
        return loss
```

These are real training steps: the optimizer runs after each one, so no data is
thrown away. The first `wait_stream` makes the side stream wait for the
previous step's optimizer update. The second makes the gradient sync wait for
this backward.

**Capture** records forward, loss and backward once:

```121:136:train/cuda_graph.py
    def _capture(self, input_ids: torch.Tensor, labels: torch.Tensor) -> None:
        self.static_input_ids = input_ids.clone()
        self.static_labels = labels.clone()
        # The caller has just reset every .grad to None (or, for impls whose
        # buckets own the gradients, zeroed the buckets in place). In the first
        # case AccumulateGrad allocates each gradient inside the capture, so the
        # gradients become graph outputs that every replay overwrites; in the
        # second the graph accumulates into the bucket views, which the caller
        # keeps zeroing between replays.
        self.graph = torch.cuda.CUDAGraph()
        with nvtx_range("graph-capture"), torch.cuda.graph(self.graph):
            self.static_loss = self._forward_backward(self.static_input_ids, self.static_labels)
        # The routers appended their aux losses while being captured. Those
        # tensors are graph outputs too: keep them and re-log them after every
        # replay, when they hold that replay's values.
        self._static_aux_losses = collect_aux_losses_for_logging()
```

This is where the **static tensors** come from: tensors that live at one
address for the graph's whole life.

| static tensor | role | the minimal example's equivalent |
| --- | --- | --- |
| `static_input_ids`, `static_labels` | input slots; each step's batch is copied in | `x` |
| `static_loss` | output slot, overwritten by each replay | `y` |
| every `param.grad` | output slots: see below | `y` |
| the routers' aux-loss values | output slots, re-logged after each replay | `y` |

The gradients need the most care. Just before capture, the trainer resets every
`.grad` to `None`. During the captured backward, autograd's `AccumulateGrad`
therefore *allocates* each gradient, inside the graph's pool. From then on,
each replay writes that step's gradient into the same tensor, overwriting the
last one. The gradients never need zeroing again, and must not be reset to
`None`: that would detach `.grad` from the memory the graph writes to, and the
optimizer would read a stale tensor.

The aux losses are a side effect that runs only once. Each MoE router appends
its aux loss to a Python list for logging, and that append happened during
capture and never again. The tensors it appended are graph outputs, though,
rewritten on every replay. The class keeps them and puts them back on the list
after each replay, so the trainer's logging code does not need to know about
graphs.

**Replay** copies the batch into the input slots and fires the graph:

```138:145:train/cuda_graph.py
    def _replay(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        with nvtx_range("graph-replay"):
            self.static_input_ids.copy_(input_ids)
            self.static_labels.copy_(labels)
            self.graph.replay()
        for aux_loss in self._static_aux_losses:
            save_aux_loss_for_logging(aux_loss)
        return self.static_loss
```

The ~930 kernel launches of forward and backward, including the
tensor-parallel all-gathers, reduce-scatters, all-reduces and the routing
broadcast inside the layers, become one `cudaGraphLaunch`.

### 5.3 Changes to the rest of the code

**`train/trainer.py`: the aux-loss scale is allocated once.** The trainer used
to build the scale for `MoEAuxLossAutoScaler` with
`torch.tensor(aux_scale, device=device)` every step. That is a copy from
pageable CPU memory, which synchronises the stream. The optimization-4 trace
(`steps_3_to_6_fused_router`, batch 128) shows it blocking the CPU for 30 ms
between forward and backward. A captured backward
also reads this tensor at a fixed address, so replacing it each step would
leave the graph reading the first one. It is now created once and updated in
place:

```304:305:train/trainer.py
    aux_scale = torch.ones((), device=device)
    MoEAuxLossAutoScaler.set_loss_scale(aux_scale)
```

```373:374:train/trainer.py
                if scaler.is_enabled():
                    aux_scale.fill_(scaler.get_scale())
```

This also removes the sync in eager mode, with or without `--cuda-graph`.

**`train/trainer.py`: gradients are not zeroed after capture.** This follows
from [section 5.2](#52-traincuda_graphpy). The one exception is
`--grad-sync-impl bucketed-views`. There, `param.grad` is a view into a flat
buffer that already exists at capture, so the captured `AccumulateGrad`
*adds* into it, and the buffer still has to be zeroed in place before each
replay:

```348:354:train/trainer.py
                if graphed is None or not graphed.captured or grads_in_buckets:
                    zero_gradients(
                        model,
                        optimizer,
                        args.grad_sync_impl,
                        bucket_size_mb=args.grad_bucket_size_mb,
                    )
```

**`train/trainer.py`: forward and backward go through the graph.** The step
calls `loss = graphed(input_ids, labels)`, and the eager `loss.backward()` is
skipped in graph mode. Gradient sync, clipping and the optimizer are untouched.

**`model/attention.py`: no RNG fork when dropout is 0.** The tensor-parallel RNG
helper swaps CUDA generator states by reading and writing them from the CPU,
which a capture forbids. With `p == 0` dropout draws nothing anyway, so the
fork is skipped:

```96:98:model/attention.py
            if self.attn_dropout.p > 0:
                with tensor_model_parallel_rng():
                    attn = self.attn_dropout(attn)
```

Graphing dropout for real would mean registering the tracked generator states
with the graph (`CUDAGraph.register_generator_state`) instead of swapping them
on the host. That is left out of this chapter.

**`train/train.py`: two flags and a guard.** `--cuda-graph` and
`--cuda-graph-warmup-steps`, plus `_check_cuda_graph_args`, which refuses
configurations that would break the capture or silently corrupt it, and says
why:

| refused | reason |
| --- | --- |
| `--pipeline-model-parallel-size > 1` | the pipeline schedule is not captured |
| `--dropout > 0` | the TP RNG tracker swaps generator states on the host |
| fp16 AMP | the GradScaler reads its scale on the host |
| `--grad-sync-impl overlapped` or `fused` | they fire collectives from Python hooks during backward, which a replay would not run |
| MoE without both `--moe-grouped-gemm` and `--moe-compile-routing` | `masked_select` and `.tolist()` are host syncs |

---

## 6. Performance

One 4× H100 80GB node (`pytorch-26.04` container), the same model as the
earlier reports: TP=2, SP, DP=2, 8 experts, top-2, 4 layers, d_model 512, seq
256, grouped GEMM, compiled routing, z-loss 1e-3, fused AdamW. Every run
includes the aux-scale fix from [section 5.3](#53-changes-to-the-rest-of-the-code),
eager ones too.

### 6.1 Throughput (unprofiled)

40-step runs, logging every 4 steps. The table averages the six windows from
step 16 to step 36. As in optimization 4, step 40 is left out because it dips
in every mode. Global tokens per step are `batch × 256 × DP 2`.

| batch | eager, `coalesced` | eager, `overlapped` | graph, `coalesced` | graph vs best eager | step ms, eager → graph |
| --- | --- | --- | --- | --- | --- |
| 8 | 175.9k tok/s | 177.7k tok/s | **369.6k tok/s** | **2.08x** | 23.3 → 11.1 |
| 128 | 734.3k tok/s | 734.9k tok/s | **743.9k tok/s** | **+1.2%** | 89.2 → 88.1 |

`overlapped` is the best eager gradient sync from optimization 3. The graph
cannot use it, so it is in the table to show that the graph's win more than
covers what giving it up costs. At both batch sizes, `overlapped` and
`coalesced` are within noise of each other in eager mode.

The loss matches across all three modes at every logged step: at batch 8 it is
9.0306 at step 40 in all three, and at batch 128 it is 8.8529 in all three.

Peak allocated memory goes up slightly with the graph (+33 MiB at batch 8, +34
MiB at batch 128). Peak *reserved* memory went down at batch 128 (30.7 GiB →
25.1 GiB). The likely reason is that the graph's activations are laid out once
in its private pool, whereas the eager steps leave the caching allocator
fragmented. That is an observation from one run, not something measured
directly.

### 6.2 Where the time went (nsys, rank 0, steps 6–9)

| | eager b8 | graph b8 | eager b128 | graph b128 |
| --- | --- | --- | --- | --- |
| step-to-step period | 31.7 ms | 11.8 ms | 93.8 ms | 88.8 ms |
| CPU time inside `train-step` | 30.4 ms | 4.2 ms | 30.5 ms | 5.0 ms |
| GPU busy | 10.4 ms (33%) | 10.6 ms (90%) | 91.0 ms (97%) | 87.4 ms (98%) |
| kernels executed | 947 | 947 | 993 | 993 |
| kernel-launch API calls | 947 | 21 | 993 | 21 |
| `cudaGraphLaunch` calls | 0 | 1 | 0 | 1 |

"GPU busy" is the union of kernel, memcpy and memset intervals, NCCL included.

**Batch 8.** The GPU runs exactly the same 947 kernels in both modes and needs
about the same ~10.5 ms for them. What changes is everything around them. In
eager mode the CPU spends 30 ms queuing those kernels, so the GPU is idle two
thirds of the time. With the graph, 926 of those launches become one graph
launch, the CPU's share of the step falls to 4 ms, and the GPU is busy 90% of
the time. The step shrinks to roughly the GPU time.

**Batch 128.** The CPU's queuing time falls just as far, from 30.5 ms to 5.0
ms, but at this batch size that time was already hidden: the GPU needs ~90 ms
per step and was busy 97% of it. A graph cannot make kernels faster, so the
unprofiled gain is 1.2%. This is the case optimization 4 described in its
section 2.5: CPU work is free whenever the GPU is the bottleneck.

**What is left outside the graph.** The 21 eager launches are the
data-parallel gradient all-reduce, clipping and the fused AdamW step. There is still one `cudaStreamSynchronize` per step, and it is
not in the step at all: it falls *between* steps, at the
`torch.stack(aux_losses).mean().item()` the trainer uses for logging.

### 6.3 A profiler caveat

nsys charges per launch, so it inflates eager, launch-heavy runs much more
than graph runs. Eager batch 8 is 31.7 ms profiled against 23.3 ms unprofiled.
The graph run is 11.8 ms against 11.1 ms. The profiled speedup (2.7x) therefore
overstates the real one (2.1x). [Optimization 1, section
5.5](optimization1-SegmentBroadcast.md) made the same point about
launch-count reductions. The throughput table is the number to quote.

---

## 7. Nuances

- **What the graph does not cover.** Gradient sync, clipping and the optimizer
  are eager. At batch 8 they are a small part of the 11.1 ms that is left.
  Capturing the optimizer too is possible, but needs AdamW with
  `capturable=True` and the learning rate as a GPU tensor updated in place,
  since a Python float would be frozen.
- **The overlapped grad sync and graphs.** `overlapped` fires bucket
  all-reduces from autograd hooks *during* backward. Inside a capture those
  hooks would run once, at capture, and decide everything about the buckets
  then. Making the two compose means moving the bucket logic onto the GPU
  rather than into Python. The `coalesced` + graph combination already beats
  either eager mode by 2x at batch 8, so this was not pursued.
- **Recompiles are fatal mid-capture.** Anything that changes `torch.compile`'s
  guard state between warmup and capture (autocast settings, grad mode, a
  shape) triggers a recompile inside the capture, and that fails. Warmup and
  capture use the identical `_forward_backward`.
- **NCCL inside the graph.** The forward's all-gathers and the routing
  broadcast, and the backward's reduce-scatters and all-reduces, are captured
  and replayed on all four ranks. That is safe because every rank captures the
  same sequence at the same step. The data-parallel gradient sync runs eagerly
  on other communicators.
- **One graph, one shape.** `drop_last=True` on the loader keeps every batch
  the same shape. A different batch size, or an eval pass with a different
  token count, would need a graph of its own.
- **Determinism.** A replay runs the same kernels as eager mode, so it is as
  deterministic as eager mode: the `index_add` in `combine` still uses atomics.
  Losses matched to four decimals at every logged step.
- **Debugging.** If capture fails, run with `--cuda-graph` off first. The guard
  in `train.py` catches the known causes. For an unknown one, the
  error names the CUDA call that was illegal mid-capture, and
  `CUDA_LAUNCH_BLOCKING=1` in an eager run usually shows where it comes from.

---

## 8. Tools

| what | how |
| --- | --- |
| eager vs graph losses at batch 8, 24 steps | `STAGE=smoke sbatch profile_cuda_graph.sbatch` |
| throughput at batch 8 and 128, plus nsys of eager and graph | `STAGE=full sbatch profile_cuda_graph.sbatch` |
| period, GPU busy, launches and syncs per step from an export | `python3 runs/ch6-interactive/analysis/graph_budget.py <export.sqlite> [--no-nccl]` |

To see the kernels inside a graph in Nsight Systems, profile with
`--cuda-graph-trace=node`. Without it, each replay shows up as a single
`cudaGraphLaunch` and one block on the GPU row.
