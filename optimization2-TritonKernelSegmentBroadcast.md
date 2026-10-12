# Optimization 2 — writing a Triton kernel, using the segment sum as the example

[Optimization 1](optimization1-SegmentBroadcast.md) replaced an autograd-derived
gather backward with `torch.segment_reduce` and took the step from 215 ms to
111 ms. That left `segment_reduce_forward_kernel` as the second-largest kernel
in the step, at **14.82 ms against 2.44 ms for all the expert matrix
multiplication combined**. This is the report of replacing it with ~40 lines of
Triton, which took it to **0.32 ms** and the end-to-end throughput from 573k to
701k tokens/second.

It is also meant to be a Triton tutorial. The kernel is small enough to read in
one sitting but hits most of the things that actually decide whether a Triton
kernel is fast: the grid, the block shape, masking, register pressure, atomics
versus a second pass, and how to tell when you are done. If you have never
written a GPU kernel, start at [section 2](#2-triton-in-fifteen-minutes) and
read straight through.

| | `torch.segment_reduce` | Triton split | Triton atomic |
| --- | --- | --- | --- |
| the segment-sum kernel, per step | 14.82 ms | **0.32 ms** | **0.31 ms** |
| step-to-step period (profiled) | 110.15 ms | **95.02 ms** | **94.64 ms** |
| GPU busy per step | 106.38 ms | 91.17 ms | 90.83 ms |
| throughput (unprofiled) | 573k tok/s | **701k tok/s** | **704k tok/s** |
| bitwise reproducible | yes | **yes** | no |

---

## Contents

1. [What we are replacing, and how we knew it was worth it](#1-what-we-are-replacing-and-how-we-knew-it-was-worth-it)
2. [Triton in fifteen minutes](#2-triton-in-fifteen-minutes)
3. [Kernel 1: the atomic version, line by line](#3-kernel-1-the-atomic-version-line-by-line)
4. [Kernel 2: the split version, and why there are two](#4-kernel-2-the-split-version-and-why-there-are-two)
5. [Tuning: how the config was actually chosen](#5-tuning-how-the-config-was-actually-chosen)
6. [Correctness: what to test in a reduction kernel](#6-correctness-what-to-test-in-a-reduction-kernel)
7. [Results](#7-results)
8. [When not to write a Triton kernel](#8-when-not-to-write-a-triton-kernel)

---

## 1. What we are replacing, and how we knew it was worth it

### 1.1 The operation

Each expert has its own bias. `grouped_mm` has no `bias` argument, so
`GroupedExperts` expands an `(E, N)` bias table into one row per token and adds
it. The backward of that expansion sums the incoming gradient rows back into
per-expert slots — a **sorted-segment sum**, sorted because the dispatcher
permuted the tokens into expert order before they arrived:

```
tokens_per_expert   [  3,   0,   2]
offs (cumulative)   [  3,   3,   5]
row_expert           0  0  0  2  2        <- sorted, by construction

grad_out (5, N)                  out (3, N)
[1 1 1 1]  ┐ expert 0            [6 6 6 6]   = 1+2+3
[2 2 2 2]  ├ rows [0,3)          [0 0 0 0]   = empty segment -> zeros
[3 3 3 3]  ┘                     [9 9 9 9]   = 4+5
[4 4 4 4]  ┐ expert 2
[5 5 5 5]  ┘ rows [3,5)
```

At the shapes this model actually runs: **65536 rows, 512 columns, 8 experts**,
bf16 in, fp32 out. Eight of these per step — four layers times two biases.

### 1.2 The roofline test

Before writing a kernel, spend two minutes deciding whether it can possibly be
worth it. For a memory-bound operation the question is just: *how many bytes
must move, and how fast can this GPU move bytes?*

```
bytes that must move  = 65536 rows x 512 cols x 2 B (bf16)  = 67.1 MB
                        (the output is 8 x 512 x 4 B = 16 KB — negligible)
H100 HBM3 bandwidth   ~ 3.35 TB/s
floor                 = 67.1 MB / 3.35 TB/s                  = 20 us
measured              = 1.93 ms
```

**96x off the floor.** That is the entire justification for this project. If the
baseline had been at 1.5 ms against a 1.2 ms floor there would be nothing to
win and the right answer would be to go optimize something else.

Do this calculation first, every time. It costs nothing and it is the
difference between a week well spent and a week spent discovering that cuBLAS
is already at 94% of peak.

### 1.3 Why the library kernel is slow

The scaling curve says exactly what is wrong. From
[`tools/bench_segment_sum.py`](tools/bench_segment_sum.py):

```
    rows   segment_reduce      effective bandwidth
    4096      0.094 ms              45 GB/s
    8192      0.150 ms              56 GB/s
   16384      0.472 ms              36 GB/s
   32768      0.974 ms              34 GB/s
   65536      1.930 ms              35 GB/s
```

Time is perfectly linear in rows and bandwidth is **flat**. A kernel that is
genuinely bandwidth-bound gets *faster per byte* as the problem grows, because
fixed overheads amortize. One that is flat is not bandwidth-bound at all — it is
running out of parallelism, with a fixed number of workers each walking a
proportionally longer road.

And you can count the workers. ATen's segment reduce assigns one thread per
**output** element. The output is `8 experts x 512 columns = 4096` elements. An
H100 has 132 SMs and room for about 270,000 resident threads, so the kernel is
using **1.5% of the machine** — which, at 35 GB/s out of 3.35 TB/s, is 1% of
peak bandwidth. The two numbers agree, which is how you know the diagnosis is
right rather than merely plausible.

This is not a bug in PyTorch. One-thread-per-output is a perfectly good design
for a segment reduce with thousands of segments. It falls apart specifically
when the segment count is tiny and the segments are huge, which is exactly what
mixture-of-experts produces and is the whole reason a custom kernel has
something to offer.

> **The general lesson.** A library kernel is tuned for the shape distribution
> its author imagined. When your shapes are unusual — very few segments, very
> skewed, very small in one dimension — check the parallelism before assuming
> the library has you covered. Flat bandwidth across problem sizes is the tell.

### 1.4 The bonus nobody counted

The torch backend has to cast before it reduces:

```python
g = grad.contiguous().float()          # materialises 67 MB -> 134 MB fp32
```

Summing thousands of bf16 values in bf16 put the bias gradient 19% away from an
fp64 reference, so the fp32 accumulation is load-bearing (that was
[optimization 1 §4.4](optimization1-SegmentBroadcast.md#44-four-details-that-decide-whether-it-works)).
But doing it with `.float()` writes a whole extra tensor to HBM and reads it
back. A kernel that accumulates in registers gets fp32 accumulation *for free*
and deletes that traffic. It shows up in the profile as `unrolled_elementwise_kernel`
dropping 8.27 ms → 7.83 ms, which nobody would have predicted from the kernel
being replaced.

---

## 2. Triton in fifteen minutes

Skip this section if you have written Triton before.

### 2.1 CUDA thinks in threads; Triton thinks in blocks

In CUDA you write the code that **one thread** runs, and you spend your time
reasoning about the other 100,000 threads: which thread reads which address, are
those addresses contiguous so the hardware can coalesce them, who needs a
`__syncthreads()`, does this shared-memory layout cause bank conflicts.

In Triton you write the code that **one program** runs, where a program is
roughly one CUDA thread block, and the values in your code are **tensors**, not
scalars. You write `tl.sum(tile, axis=0)` and the compiler decides how to spread
that across the warps, where to stage data, and how to vectorize the loads.

The trade is real in both directions. You give up the last 10-20% that a
hand-written CUDA kernel can reach, and you give up control over shared memory
layouts. You get a kernel in 40 lines that you can read six months later.

### 2.2 The seven things you need to know

**1. The grid.** You choose how many programs launch, as a 1-, 2- or 3-D tuple.
Each program finds out who it is with `tl.program_id(axis)`. This is the single
most important design decision in the kernel, because it is where the
parallelism comes from — and it is precisely what ATen got wrong above.

```python
grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))   # 2-D grid
kernel[grid](...)                                            # launch
```

**2. Block shapes are compile-time constants.** Any tensor inside the kernel
must have a shape known at compile time, and in practice a power of two.
That is what `tl.constexpr` means in the signature: Triton compiles a *separate
binary* for every distinct value you pass.

```python
BLOCK_M: tl.constexpr        # a number baked into the generated code
M                            # a plain runtime argument
```

**3. Pointers are arithmetic, loads are explicit.** There is no indexing syntax.
You build a tensor of addresses and load from all of them at once. For a
row-major `(M, N)` tensor, element `(r, c)` lives at `ptr + r * N + c`:

```python
rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)     # (BLOCK_M,)  which rows
cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)     # (BLOCK_N,)  which columns
addrs = ptr + rows[:, None] * N + cols[None, :]    # (BLOCK_M, BLOCK_N)
```

`[:, None]` and `[None, :]` broadcast exactly as in NumPy. This is also where
coalescing is decided: the *last* index should vary fastest along `cols`, which
it does here, so consecutive lanes read consecutive addresses.

**4. Masks handle the ragged edge.** `M` is rarely a multiple of `BLOCK_M`, so
the last program would read past the end. Every load and store takes a `mask`,
and loads take an `other` for what to substitute where the mask is false:

```python
tile = tl.load(addrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0)
```

Choosing `other=0.0` for a sum is not cosmetic — it means the padding
contributes nothing and you never have to mask again downstream. Picking the
identity element of whatever reduction you are doing is a habit worth forming.

**5. Reductions collapse an axis.** `tl.sum(x, axis=0)` turns `(BLOCK_M,
BLOCK_N)` into `(BLOCK_N,)`. Also `tl.max`, `tl.min`, `tl.where` (elementwise
select), `tl.minimum`/`tl.maximum` (elementwise min/max of two tensors — not the
same functions as the reductions, which trips everyone up once).

**6. `num_warps` is how many warps run your program.** A warp is 32 threads
executing in lockstep — the hardware's scheduling unit, not a software concept —
so `num_warps=4` means 128 threads. You never see those threads in the code: you
write `tl.sum` on a whole tile and the compiler chops the tile up and hands one
piece to each thread. `num_warps` is how you tell it how many pieces to make:

```
elements per thread = BLOCK_M * BLOCK_N / (num_warps * 32)
```

Note that it is not a kernel argument — it sits in the launch next to the
constexprs but has no matching parameter in the signature, because Triton
consumes it itself. Like the constexprs it is part of the compilation cache key.

It is therefore not an independent knob from the block shape, and **both
directions hurt**. Too few warps and each thread holds too much of the tile to
fit in registers ([section 5.2](#52-the-register-cliff)). Too many and each
thread has too little work to cover memory latency, while `tl.sum` has more
warps to combine partial sums across. Aim for 64–256 elements per thread; for a
`128x128` tile that means 4 warps, which is also Triton's default.

**7. Accumulate in fp32 explicitly.** `tl.load` gives you the dtype that is in
memory. `.to(tl.float32)` on the loaded value costs nothing (it happens in
registers) and is almost always what you want for a reduction.

### 2.3 What you choose versus what the compiler chooses

| you choose | the compiler chooses |
| --- | --- |
| the grid — where parallelism comes from | how to map your tile onto threads |
| block shapes (`BLOCK_M`, `BLOCK_N`) | vectorization width of loads/stores |
| `num_warps`, `num_stages` | shared-memory staging and swizzling |
| the algorithm (atomics vs two-pass) | instruction scheduling, software pipelining |
| the dtype you accumulate in | register allocation (and spilling, if you ask too much) |

Everything in the left column is yours to get right. Everything in the right
column you influence only indirectly — which is why tuning a Triton kernel means
sweeping the left column and measuring, rather than reading assembly.

---

## 3. Kernel 1: the atomic version, line by line

The fix for "not enough parallelism" is to parallelize over **rows** instead of
over outputs. Rows are the thing there are 65536 of.

```68:78:model/moe/segment_sum.py
    @triton.jit
    def _segment_sum_atomic_kernel(
        grad_ptr,        # (M, N) — any float dtype, row-major
        row_expert_ptr,  # (M,) integer, non-decreasing
        out_ptr,         # (E, N) fp32, pre-zeroed
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
```

**The grid.** Two-dimensional, over row blocks and column blocks:

```python
grid = (triton.cdiv(M, block_m), triton.cdiv(N, bn))
```

At 65536 rows, 512 columns and `BLOCK_M=BLOCK_N=128` that is `512 x 4 = 2048`
programs, each with 4 warps — about 8200 warps against ATen's 4096 *threads*.
The parallelism now grows with the data, which is the whole ballgame.

**Who am I, and what do I own.**

```python
pid_m = tl.program_id(0)
pid_n = tl.program_id(1)

rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
row_mask = rows < M
col_mask = cols < N
```

**Load the tile and widen it.**

```python
tile = tl.load(
    grad_ptr + rows[:, None] * N + cols[None, :],
    mask=row_mask[:, None] & col_mask[None, :],
    other=0.0,
).to(tl.float32)
```

One `(BLOCK_M, BLOCK_N)` tile of bf16 arrives, becomes fp32 in registers, and
the out-of-range rows are zeros that will not disturb the sum. This single line
is the `.float()` cast that the torch backend pays 67 MB of HBM traffic for.

**Which experts does this block touch?**

```python
eid = tl.load(row_expert_ptr + rows, mask=row_mask, other=0)

e_lo = tl.min(tl.where(row_mask, eid, 0x7FFFFFFF), axis=0)
e_hi = tl.max(tl.where(row_mask, eid, -1), axis=0)
```

Here is where the sortedness is cashed in. Because `row_expert` is
non-decreasing, the experts appearing in any contiguous block of rows form a
**contiguous range** `[e_lo, e_hi]` — and with 128-row blocks and experts
holding thousands of rows each, that range is almost always a single expert.

The two `tl.where` calls push the masked-out rows past both ends of the range so
they cannot widen it: `0x7FFFFFFF` loses every `min`, `-1` loses every `max`.
Without that, the `other=0` padding would drag `e_lo` down to 0 and the loop
below would run over every expert from 0 upward.

**Reduce and commit.**

```python
for e in range(e_lo, e_hi + 1):
    keep = row_mask & (eid == e)
    part = tl.sum(tl.where(keep[:, None], tile, 0.0), axis=0)
    tl.atomic_add(out_ptr + e * N + cols, part, mask=col_mask)
```

Three things worth pausing on.

*The loop bounds are runtime values.* Triton supports `range()` over scalars
computed inside the kernel — it lowers to a real loop with a dynamic trip count.
A static `tl.static_range` would have been wrong here: a block can legitimately
span many experts when several experts have only a handful of rows, which is
exactly the imbalanced-router case.

*Selection is masking, not branching.* There is no "extract the rows belonging
to expert `e`" in a block programming model. You zero out everything else and
sum the whole tile. It looks wasteful and is not: the arithmetic is free
compared to the memory traffic, and the alternative — divergent control flow —
is what you are trying to avoid.

*`tl.atomic_add` is what lets this work at all.* Many row blocks contribute to
the same expert and they run concurrently with no way to coordinate. fp32
atomics are native on H100 and cheap here: with ~125 row blocks per expert,
each output element receives ~125 atomic adds, which is nothing. The output
must be **pre-zeroed** (`torch.zeros`, not `torch.empty`) since atomics
accumulate into whatever is there — and that pre-zeroing is also what makes an
expert with no rows come out as exact zeros rather than garbage.

If any of that is still abstract, [section 4.1](#41-a-worked-example-the-same-eight-rows-through-both-kernels)
prints what each of this kernel's programs actually does on an eight-row input.

---

## 4. Kernel 2: the split version, and why there are two

The atomic kernel has one flaw, and it is not performance. Floating-point
addition is not associative, and atomics commit in whatever order the scheduler
produces, so **the same input gives bitwise different results from run to run.**
The harness checks this explicitly:

```
=== determinism: 5 repeats, bitwise ===
  triton_atomic      varies
  triton_split       bitwise reproducible
```

For most training that is a non-issue — the variation is at the level of the
last bits of fp32. But "my loss curve does not reproduce exactly" is a miserable
thing to debug six months later, and the deterministic version turned out to
cost nothing, so it is worth having.

The fix is to give every program a **disjoint** slice of the input so no two
programs ever touch the same output. Cut each expert's rows into a fixed
`SPLITS` chunks, sum each chunk independently into its own slot, and reduce the
small partial buffer afterwards:

```107:117:model/moe/segment_sum.py
    @triton.jit
    def _segment_sum_split_kernel(
        grad_ptr,      # (M, N)
        offs_ptr,      # (E,) cumulative row *ends*
        partial_ptr,   # (E, SPLITS, N) fp32
        N,
        SPLITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
```

**A 3-D grid**, `(num_experts, SPLITS, column blocks)` = `8 x 32 x 4 = 1024`
programs. Note that parallelism no longer scales with rows — it is fixed by
`SPLITS` — which is why `SPLITS` has to be large enough to fill the GPU.

**Each program computes its own slice bounds** instead of being told them:

```python
start = tl.load(offs_ptr + e - 1, mask=e > 0, other=0).to(tl.int32)
end = tl.load(offs_ptr + e).to(tl.int32)

chunk = (end - start + SPLITS - 1) // SPLITS
lo = start + s * chunk
hi = tl.minimum(lo + chunk, end)
```

The masked load is a small trick worth stealing: expert 0 has no predecessor, so
`offs_ptr - 1` would be out of bounds. `mask=e > 0, other=0` means the load
*does not happen* for `e == 0` and the value 0 is substituted — no branch, no
out-of-bounds read.

**Then a sequential loop over the slice**, accumulating into a `(BLOCK_N,)`
register vector:

```python
acc = tl.zeros([BLOCK_N], dtype=tl.float32)

for r0 in range(lo, hi, BLOCK_M):
    rows = r0 + tl.arange(0, BLOCK_M)
    row_mask = rows < hi
    tile = tl.load(..., other=0.0).to(tl.float32)
    acc += tl.sum(tile, axis=0)

tl.store(partial_ptr + (e * SPLITS + s) * N + cols, acc, mask=col_mask)
```

An expert with zero rows gives `lo >= hi`, the loop body never executes, and
`acc` stays zero — the empty-segment case handled by construction rather than by
a special case.

The second pass is one line of PyTorch, because `(8, 32, 512)` is 512 KB and not
worth a kernel of its own:

```183:184:model/moe/segment_sum.py
    return partial.sum(dim=1)
```

### 4.1 A worked example: the same eight rows through both kernels

Block-level GPU code is hard to read for one specific reason: you are writing the
body of *one* program out of a thousand, and the question you actually want
answered — **which rows does this particular program touch, and where does it
write them** — never appears in the source.

So here is every program of both kernels, on a problem small enough to check by
hand. [`tools/trace_segment_sum.py`](tools/trace_segment_sum.py) re-implements
both kernels in plain PyTorch and prints this; it needs no GPU, and it asserts at
the end that the two agree.

```bash
python -m tools.trace_segment_sum
```

Three experts, four columns, token counts `[0, 3, 5]` — so eight rows, with
expert 0 empty. Row `i` is filled with the value `i + 1`, which makes every
partial sum below recognisable:

```
counts     [0, 3, 5]
offs       [0, 3, 8]        (cumulative row ends)
row_expert [1, 1, 1, 2, 2, 2, 2, 2]
grad is (M=8, N=4); row i is filled with i+1
expected   [0.0, 6.0, 30.0]  per column
```

The answer we are looking for is `out[0] = 0`, `out[1] = 1+2+3 = 6`, and
`out[2] = 4+5+6+7+8 = 30`.

#### The atomic kernel: two programs, each owning a rectangle of rows

With `BLOCK_M = 4` the grid is `(row blocks, col blocks) = (2, 1)`:

```
program (0,0): owns rows [0,1,2,3]  row_expert=[1,1,1,2]  -> expert range [1,2], loop runs 2x
    e=1: keep=[T,T,T,F] -> partial [6,6,6,6]   -> ATOMIC ADD into out[1]
    e=2: keep=[F,F,F,T] -> partial [4,4,4,4]   -> ATOMIC ADD into out[2]
program (1,0): owns rows [4,5,6,7]  row_expert=[2,2,2,2]  -> expert range [2,2], loop runs 1x
    e=2: keep=[T,T,T,T] -> partial [26,26,26,26] -> ATOMIC ADD into out[2]
```

A program is handed rows and has **no idea whose they are** until it loads
`row_expert`. Program (0,0) happens to straddle the boundary between experts 1
and 2, so its loop runs twice and it masks the same tile differently each time.
Program (1,0) sits entirely inside expert 2, so its loop runs once — which is the
common case at real block sizes, where experts hold thousands of rows each.

The important line is the last one. **`out[2]` is written by two different
programs**, `4` from one and `26` from the other, running concurrently with no
way to coordinate. That is why the write must be `tl.atomic_add` and why the
output must start life as `torch.zeros`. It is also exactly why the result is not
bitwise reproducible: whether the hardware commits `4 + 26` or `26 + 4` is the
scheduler's business, and in floating point those are not always the same number.

Note too that `out[0]` is never touched by any program. The empty expert gets its
zeros from the pre-zeroing, not from anything the kernel does.

#### The split kernel: six programs, each owning a slice of one expert

With `SPLITS = 2` the grid is `(experts, splits, col blocks) = (3, 2, 1)`:

```
program (0,0,0): expert 0 owns rows [0,0), chunk=0 -> takes rows [0,0)  []        -> store partial[0,0] = 0
program (0,1,0): expert 0 owns rows [0,0), chunk=0 -> takes rows [0,0)  []        -> store partial[0,1] = 0
program (1,0,0): expert 1 owns rows [0,3), chunk=2 -> takes rows [0,2)  [[0,1]]   -> store partial[1,0] = 3
program (1,1,0): expert 1 owns rows [0,3), chunk=2 -> takes rows [2,3)  [[2]]     -> store partial[1,1] = 3
program (2,0,0): expert 2 owns rows [3,8), chunk=3 -> takes rows [3,6)  [[3,4,5]] -> store partial[2,0] = 15
program (2,1,0): expert 2 owns rows [3,8), chunk=3 -> takes rows [6,8)  [[6,7]]   -> store partial[2,1] = 15
```

Now trace program `(2,0,0)` line by line against the kernel source, because this
is the part that does not read like anything familiar:

```python
e, s = 2, 0                                    # from tl.program_id(0) and (1)

start = tl.load(offs_ptr + e - 1, ...)         # offs[1] = 3
end   = tl.load(offs_ptr + e)                  # offs[2] = 8
                                               # so expert 2 owns rows [3, 8)

chunk = (end - start + SPLITS - 1) // SPLITS   # ceil(5 / 2) = 3
lo = start + s * chunk                         # 3 + 0*3 = 3
hi = tl.minimum(lo + chunk, end)               # min(6, 8) = 6
                                               # so *this* program owns rows [3, 6)
```

The `chunk` line is only a ceiling divide: cut 5 rows into 2 pieces, so pieces of
3, and let the last piece take whatever is left — which is what
`tl.minimum(..., end)` enforces. Program `(2,1,0)` runs the same arithmetic with
`s = 1`, gets `lo = 6, hi = 8`, and picks up the remaining two rows.

Then it walks *its own* rows sequentially, accumulating a single `(BLOCK_N,)`
vector rather than holding a tile:

```python
acc = tl.zeros([BLOCK_N], dtype=tl.float32)
for r0 in range(lo, hi, BLOCK_M):      # rows 3,4,5  ->  acc = 4+5+6 = 15
    acc += tl.sum(tile, axis=0)
tl.store(partial_ptr + (e * SPLITS + s) * N + cols, acc)
```

No two programs share a destination, so this is a plain `tl.store`. The
`(E, SPLITS, N)` buffer is then reduced in one line of PyTorch:

```
partial.sum(dim=1):   [0+0, 3+3, 15+15]  =  [0, 6, 30]   <- identical to the atomic result
```

And the empty expert needs no special case at all: `start == end == 0` gives
`chunk = 0`, so `lo == hi`, so the loop body never executes and `acc` stays zero.

#### The difference, stated plainly

**The atomic kernel slices the input; the split kernel slices the output.**

A program in the atomic kernel is given a rectangle of rows and has to discover
which experts it landed on. A program in the split kernel is given an *identity*
— "you are expert 2, chunk 0" — and has to go find its rows. Everything else
follows from that one choice: who can collide on a write, whether you need
atomics, whether you need a partial buffer, whether the answer is reproducible,
and where the parallelism comes from.

One edge case the toy example does not reach. For a very short segment the
trailing chunks can compute `hi < lo` — a segment of 1 row with `SPLITS = 4`
gives `chunk = 1`, so `s = 2` computes `lo = 2, hi = 1`. The loop is a `range`
whose start is past its stop, so it simply does not run. Harmless here, but it is
the class of thing to check deliberately when you write one of these:

```bash
python -m tools.trace_segment_sum --counts 1 0 9 --splits 4
```

### 4.2 The two designs side by side

| | atomic | split |
| --- | --- | --- |
| grid | `(row blocks, col blocks)` — grows with rows | `(E, SPLITS, col blocks)` — fixed |
| writes | `tl.atomic_add`, contended | `tl.store`, disjoint |
| extra memory | none | `(E, SPLITS, N)` = 512 KB |
| extra kernel | none | one `reduce_kernel`, +0.05 ms |
| reproducible | no | yes |
| time @ 65536 rows | 0.049 ms | 0.055 ms |
| load balance | even — blocks are uniform | uneven — an empty expert's 32 programs exit immediately |

Both ship, and `--moe-segment-sum-backend` picks between them and `torch`.
`triton_split` is the default: the determinism is worth more than the 0.006 ms,
and a backend that silently changes its answer run to run is a bad thing to
hand someone who has not read this document.

> **The general lesson.** "Accumulate with atomics" and "accumulate into private
> partials, then reduce" are the two ways to do any parallel reduction, and the
> choice is usually about determinism and contention rather than speed. Write
> the atomic one first because it is simpler; write the split one when you need
> reproducibility or when contention actually shows up in a profile.

---

## 5. Tuning: how the config was actually chosen

### 5.1 Sweep, do not guess

There are three knobs — `BLOCK_M`, `BLOCK_N`, `num_warps` — and no way to reason
your way to the answer, because the compiler's decisions depend on all three
together. So measure all 36 combinations. `--sweep-blocks` in the harness does
exactly that, and the useful finding is how *flat* the surface mostly is:

```
=== tiling sweep, triton_atomic, rows=65536 ===
 BLOCK_M  BLOCK_N  warps  elem/thr   regs   spill        ms     GB/s
      32       64      2        32     72       0     0.068      988
      32      128      4        32     72       0     0.064     1049
      64      128      2       128    166       0     0.053     1276
     128       64      4        64     96       0     0.050     1333
     128      128      4       128    168       0     0.050     1350     <- best
     128      128      8        64    135       0     0.066     1012
     256       64      8        64     98       0     0.053     1271
     ...
  best: BLOCK_M=128 BLOCK_N=128 num_warps=4 at 0.050 ms
```

Most configurations land within 30% of each other. Getting into that band is
easy; the last 30% is rarely where the money is. **The reason to sweep is not to
find the best config, it is to find out whether you have accidentally picked a
catastrophic one.**

### 5.2 The register cliff

Because three of the 36 configurations are catastrophic:

```
 BLOCK_M  BLOCK_N  warps  elem/thr   regs   spill        ms     GB/s
     128      256      2       512    168     642     0.250      268
     256      128      2       512    168     650     0.264      254
     256      256      4       512    168     642     0.270      249
     256      256      2      1024     56    1686     0.487      138
```

Five to ten times slower than their neighbours. The `spill` column is the
explanation, and it is measured, not guessed — Triton hands back the compiled
kernel from a launch and it carries ptxas's register and spill counts
(`occupancy()` in the harness reads them).

Here is the whole model, and it predicts all 36 rows:

```
elements per thread = BLOCK_M * BLOCK_N / (num_warps * 32)
```

Each fp32 tile element the thread holds needs a register. NVIDIA GPUs cap a
thread at **255 registers**. So:

| elem/thr | measured regs | spill | result |
| --- | --- | --- | --- |
| 32 | 72 | 0 | fine |
| 64 | 96–128 | 0 | fine |
| 128 | 166–187 | 0 | fine |
| 256 | 255 (capped) | 36–62 B | fine — a trivial spill |
| 512 | 168 | ~645 B | **5x slower** |
| 1024 | 56 | 1686 B | **10x slower** |

Note `regs ≈ elem/thr + 40` right up until the 255 cap, and then ptxas gives up:
at 512 elements per thread it allocates *fewer* registers and spills the rest to
local memory. "Local memory" is a euphemism — it is device memory. A kernel
whose entire job is to stream 67 MB from HBM now also writes and re-reads its
working set through HBM, and you lose 5x.

Two practical consequences:

- **Keep `BLOCK_M * BLOCK_N / (num_warps * 32)` at or under 256.** If you want a
  bigger tile, raise `num_warps` at the same time. `256x256` is fine with 8
  warps (0.055 ms) and a disaster with 2 (0.487 ms) — same tile, same work, 9x
  apart.
- **A small spill is harmless.** 36–62 bytes cost nothing measurable. Do not
  chase `n_spills == 0` for its own sake; chase the hundreds-of-bytes cliff.

But do not read that as "more warps is safer", because the other end of the
range costs you too — and without any spilling to point at:

```
 BLOCK_M  BLOCK_N  warps  elem/thr   regs   spill        ms
      32       64      2        32     72       0     0.068
      32       64      4        16     40       0     0.070
      32       64      8         8     40       0     0.091
     128      128      4       128    168       0     0.050     <- best overall
     128      128      8        64    135       0     0.066
```

At 8 elements per thread there is not enough work to cover memory latency, and
`tl.sum(axis=0)` has eight warps' worth of partial sums to combine through
shared memory instead of two. The `128x128` pair is the cleanest statement of
it: going from 4 warps to 8 *lowered* register pressure, 168 → 135 with no
spill either way, and still lost 30%. Low register pressure is a constraint,
not the objective.

### 5.3 Why the split kernel has no cliff

Run the same sweep on the split kernel and the cliff is simply absent — worst
case 0.063 ms against a best of 0.053, and `256x256` with 2 warps (1024
elements per thread!) reports **zero spill**:

```
=== tiling sweep, triton_split, rows=65536 ===
     128      256      2       512    255      50     0.063     1073
     256      256      2      1024    148       0     0.057     1181
     256      256      8       256    164       0     0.055     1225
```

The difference is the **live range** of the tile, and it is the most
transferable thing in this document.

In the atomic kernel the tile is loaded once and then used *inside* the
`for e in range(e_lo, e_hi + 1)` loop. The compiler cannot prove that loop runs
only once, so the entire fp32 tile has to stay in registers across it.

In the split kernel the tile is loaded and immediately consumed:

```python
acc += tl.sum(tile, axis=0)
```

`tile` is dead on the next line. The compiler is free to fetch it in pieces,
reduce each piece, and never hold the whole thing — so register use tracks
`BLOCK_N`, not `BLOCK_M * BLOCK_N`. That is why `regs` tops out around 164 no
matter how big the tile gets.

> **The general lesson.** Register pressure is not about how much data you
> touch, it is about how much data is *simultaneously live*. Loading a big tile
> and immediately reducing it is cheap. Loading a big tile and holding it across
> a loop is what fills the register file. If a Triton kernel spills, look for a
> value whose live range spans a loop before you shrink the block size.

### 5.4 The `SPLITS` knob

`SPLITS` is the split kernel's only extra parameter, and it trades parallelism
against the size of the partial buffer and the cost of the second pass:

```
  SPLITS  programs        ms     GB/s
       4       128     0.066     1017
       8       256     0.055     1212
      16       512     0.053     1270
      32      1024     0.054     1236
      64      2048     0.052     1292
     128      4096     0.054     1232
     256      8192     0.063     1064
```

A broad plateau from 16 to 128 and a penalty at both ends: too few programs to
fill 132 SMs at `SPLITS=4`, and at `SPLITS=256` a `(8, 256, 512)` partial buffer
whose reduction starts to cost more than it saves. 32 is pinned as the default,
in the middle of the plateau rather than at the measured minimum, because the
minimum is inside the noise and the plateau is not.

### 5.5 Pinned constants, not `@triton.autotune`

Triton ships an `@triton.autotune` decorator that benchmarks a list of configs
at runtime and caches the winner per input shape. It is the right tool when
shapes vary a lot. It is the wrong tool here, for two reasons: it re-benchmarks
whenever it sees a new shape (and our row count changes every step with the
router's distribution), and benchmarking inside a training step means
synchronising the device, which is exactly what
[optimization 1](optimization1-SegmentBroadcast.md) spent its time removing.

So the sweep results are frozen as module constants with a comment saying where
they came from:

```56:63:model/moe/segment_sum.py
# Winners of the sweep in tools/bench_segment_sum.py on an H100 at
# (65536 rows, 8 experts, 512 columns). The surface is flat near the optimum —
# most configs land within 15% — but large tiles with too few warps fall off a
# cliff when the tile stops fitting in the register file, so these are pinned
# rather than guessed.
_BLOCK_M = 128
_BLOCK_N = 128
_NUM_WARPS = 4
```

The flatness of the surface is what makes this safe. If the optimum were sharp,
pinning a config tuned on one GPU would be a trap on the next one.

---

## 6. Correctness: what to test in a reduction kernel

A fast wrong kernel is worse than a slow right one, and reduction kernels fail
in characteristic ways. The harness checks four things; each one corresponds to
a real class of bug.

**1. Against a higher-precision reference, not against the thing you replaced.**
Both the old and new kernels accumulate in fp32 and will disagree in the last
bits. Comparing them to each other tells you nothing about which is right. An
fp64 segment sum is the ground truth:

```
=== correctness: max error vs an fp64 segment sum ===
rows=65536  tokens per expert: [0, 3, 12946, 4811, 15954, 15898, 5633, 10291]
  segment_reduce     rel err  1.99e-07   empty-segment max 0.0e+00   [ok]
  index_add_         rel err  2.31e-07   empty-segment max 0.0e+00   [ok]
  triton_atomic      rel err  2.04e-07   empty-segment max 0.0e+00   [ok]
  triton_split       rel err  1.10e-07   empty-segment max 0.0e+00   [ok]
```

The Triton kernels are no worse than the library, and the split one is
marginally *better* — a fixed-order tree-shaped reduction accumulates less error
than one long serial chain.

**2. The degenerate segments.** Expert 0 gets **zero** rows and expert 1 gets
**three**. Empty segments are where hand-written reductions break: a loop with
`lo >= hi`, a `cdiv` by zero, an uninitialised accumulator, a buffer that was
`torch.empty` instead of `torch.zeros`. The test asserts *exact* zeros, not
approximate ones, because there is no correct nonzero answer.

**3. Determinism, as an explicit expectation rather than a discovery.** Run each
kernel five times on identical input and assert what you believe: the atomic one
varies, the split one does not.

**4. The real shapes, including the real dtypes.** `row_expert` comes out of
`torch.searchsorted` as **int64**, not int32. Benchmarking with int32 would have
been a quiet 2x understatement of the index traffic, so `make_problem()` builds
its tensors with the same two lines production uses:

```82:89:tools/bench_segment_sum.py
def make_problem(num_experts: int, rows: int, cols: int, device):
    """Build the exact tensors ``GroupedExperts.forward`` would hand the backward."""
    counts = make_counts(num_experts, rows, device)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    # Same two lines as GroupedExperts._row_expert_ids, including the int64
    # searchsorted returns — benchmarking a narrower index would flatter us.
    idx = torch.arange(rows, device=device, dtype=offs.dtype)
    row_expert = torch.searchsorted(offs, idx, right=True)
```

And the harness imports the kernels from `model/moe/segment_sum.py` rather than
keeping its own copy, so there is no way for the benchmarked code and the
trained code to drift apart.

Beyond the microbenchmark, `tools/check_grouped_experts.py` runs the full expert
bank against an fp32 sequential reference on every backend at TP=1 and TP=2.
All three pass with the same error budget.

---

## 7. Results

### 7.1 The kernel in isolation

```
    rows        segment_reduce            index_add_         triton_atomic          triton_split
    4096       0.094 ms     45GB/s       0.089 ms     47GB/s       0.031 ms    137GB/s       0.042 ms     99GB/s
    8192       0.150 ms     56GB/s       0.110 ms     76GB/s       0.030 ms    280GB/s       0.042 ms    202GB/s
   16384       0.472 ms     36GB/s       0.153 ms    109GB/s       0.031 ms    544GB/s       0.042 ms    401GB/s
   32768       0.974 ms     34GB/s       0.241 ms    140GB/s       0.034 ms    994GB/s       0.042 ms    806GB/s
   65536       1.930 ms     35GB/s       0.464 ms    145GB/s       0.049 ms   1364GB/s       0.055 ms   1226GB/s
```

**39x at the production shape**, and the gap widens with rows because the
baseline's bandwidth is flat while the Triton kernels' climbs. Below ~32768 rows
the Triton time barely moves (0.030 → 0.034 ms): the kernel is finishing faster
than it can be launched, so what is being measured there is launch overhead, not
the reduction.

### 7.2 In the step

nsys, rank 0, steps 3–6, four H100s at TP=2 with sequence parallelism, batch 128
× sequence 256 — the same recipe as optimization 1 so the numbers are
comparable.

| metric | `segment_reduce` | triton split | triton atomic |
| --- | --- | --- | --- |
| mean NVTX `train-step` width | 65.64 ms | 65.42 ms | 64.79 ms |
| **step-to-step period** | **110.15 ms** | **95.02 ms** | **94.64 ms** |
| GPU busy per step | 106.38 ms | 91.17 ms | 90.83 ms |
| kernels launched per step | 1467 | 1439 | 1439 |
| time outside `train-step` ranges | 44.63 ms | 29.38 ms | 29.81 ms |
| GPU utilisation | 96.6% | 96.0% | 96.0% |

Per-kernel, GPU time per step:

```
kernel                                       torch     split    atomic
----------------------------------------------------------------------
segment_reduce_forward_kernel               14.819     0.000     0.000
_segment_sum_split_kernel                    0.000     0.316     0.000
_segment_sum_atomic_kernel                   0.000     0.000     0.313
unrolled_elementwise_kernel                  8.272     7.830     7.832
reduce_kernel                                0.949     1.000     0.950
CatArrayBatchedCopy_alignedK_contig          4.478     4.459     4.468
Kernel2 (attention)                         20.96     20.96     20.96
----------------------------------------------------------------------
TOTAL                                       106.38     91.18     90.84
```

Reading the diff line by line:

- **`segment_reduce_forward_kernel`: 14.82 ms → 0.** Replaced by 0.32 ms of
  Triton across the same 8 calls per step. That is **46x in situ**, slightly
  better than the microbenchmark's 39x because the real row count varies with
  the router and some calls are smaller.
- **`unrolled_elementwise_kernel`: −0.44 ms.** The `.float()` cast, gone. 158
  launches per step → 138.
- **`CatArrayBatchedCopy`: 11 launches → 3.** The `torch.cat([zeros(1), offs])`
  that built `segment_reduce`'s boundary array, eight times a step, also gone.
- **`reduce_kernel`: +0.05 ms, 38 launches → 46** in the split run only. That is
  the `partial.sum(dim=1)` second pass — exactly 8 more, one per call. The price
  of determinism, visible and tiny.
- **Attention, the softmaxes, the grouped GEMMs: unchanged**, as they must be.
  Nothing in this work touches them, and a diff that moved them would mean
  something had gone wrong with the measurement.

Note the NVTX width column one more time: 65.64 → 65.42 ms. By that measure
this change was worth 0.3%, while the honest clock says 16%. An NVTX range
measures how long the CPU took to *queue* the step, and this change does not
touch the CPU at all. [Optimization 1 §3.1](optimization1-SegmentBroadcast.md#31-pick-a-clock-that-cannot-lie)
made this point; it is still true.

### 7.3 End to end, without the profiler

Sixteen steps, batch 128, steady state:

| | `torch` | triton split | triton atomic |
| --- | --- | --- | --- |
| loss @ step 4 | 11.0008 | 11.0007 | 11.0007 |
| loss @ step 8 | 10.8044 | 10.8044 | 10.8045 |
| loss @ step 12 | 10.4967 | 10.4967 | 10.4968 |
| loss @ step 16 | 10.1951 | 10.1951 | 10.1951 |
| **throughput** | **573k tok/s** | **701k tok/s** | **704k tok/s** |
| **step time** | **114 ms** | **93.5 ms** | **93.1 ms** |

**1.22x end to end**, with loss curves agreeing to four decimal places. Which is
what a pure performance change is supposed to look like.

One methodological note. Optimization 1 found nsys inflating its sequential
baseline by 48%, because the profiler charges per kernel launch and that run was
CPU-bound. Here the profiled step times (110.15 / 95.02 ms) and the unprofiled
ones (114 / 93.5 ms) agree within a few percent, because all three runs are
GPU-bound and absorb the profiler's cost in slack they already had. When
profiled and unprofiled numbers agree, you can stop worrying about which to
quote.

### 7.4 What is left

The step is now 91 ms of GPU time, of which attention is 21 ms and the expert
math is 2.4 ms. The segment sum has gone from the second-largest kernel to
invisible. The remaining large items — `vectorized_elementwise_kernel` at 12.3
ms across 384 launches, `elementwise_kernel` at 9.9 ms, the NCCL collectives at
~14 ms — are all many-small-kernels problems rather than one-slow-kernel
problems, so the next win is fusion or CUDA graphs, not another hand-written
kernel.

And the Triton kernel itself is at 1364 GB/s against a ~3350 GB/s machine, so
there is nominally 2.4x left in it. There is not really: at 49 µs per call,
launch overhead and the tail effect of 2048 programs draining are a large
fraction of the time, and the whole kernel is now 0.3% of the step. Which brings
us to the last section.

---

## 8. When not to write a Triton kernel

**Do the roofline calculation first.** Bytes that must move, divided by the
GPU's bandwidth. If the existing kernel is within 2x of that, close the editor.
This one was 96x off, which is why it was worth a day.

**Check that the library kernel is slow for a structural reason.** Flat
bandwidth across problem sizes meant insufficient parallelism, and insufficient
parallelism is something a different grid can fix. "It feels slow" is not a
diagnosis and will not tell you what to write.

**Know what invariant you have that the library does not.** Every one of these
kernels is fast because `row_expert` is sorted and `offs` already exists. Had
the rows been in arbitrary order, the best available answer really would have
been a general sort-then-reduce, and PyTorch's would have been hard to beat.
*The optimization is never "Triton"; it is the invariant. Triton is just how you
tell the machine about it.*

**Stop when the kernel stops being the bottleneck.** 1364 GB/s is 41% of peak
and that is fine. The kernel is 0.3% of the step. Another 2x would buy 0.15% and
cost another day.

### The checklist

1. Compute the roofline floor. Is the current kernel more than ~2x off it?
2. Plot time versus problem size. Flat bandwidth means a parallelism problem.
3. Count the work items the current kernel creates, against the ~270k threads
   the GPU can hold.
4. Decide the grid first. It is the only decision that determines whether the
   kernel can be fast.
5. Write the atomic version. Pre-zero the output.
6. Test against a higher-precision reference, with an empty segment and a
   3-element segment in the input.
7. Sweep `BLOCK_M` × `BLOCK_N` × `num_warps`, printing `n_regs` and `n_spills`.
   Keep elements-per-thread ≤ 256.
8. If you need reproducibility, write the disjoint-partition version and check
   it bitwise.
9. Profile it in the real step. Confirm the kernel you expected to disappear
   disappeared, and that nothing else moved.
10. Compare profiled against unprofiled step times before quoting a speedup.

### Reproducing this

```bash
# what every program of both kernels does, on 8 rows (no GPU needed)
python -m tools.trace_segment_sum

# microbenchmark, correctness, determinism, and all three sweeps (1 GPU)
sbatch bench_segsum.sbatch

# three-way nsys profile + unprofiled throughput (4 GPUs)
sbatch profile_segsum.sbatch
python runs/ch6-interactive/analysis/triton/compare.py

# or directly
python -m tools.bench_segment_sum --sweep-blocks
python -m tools.check_grouped_experts --moe-segment-sum-backend triton_split
python -m train.train ... --moe-grouped-gemm --moe-segment-sum-backend triton_split
```
