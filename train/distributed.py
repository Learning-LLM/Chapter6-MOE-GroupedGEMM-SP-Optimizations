"""Distributed helpers: process group setup, model parallel, and gradient sync."""

from __future__ import annotations

import os
import weakref

import torch
import torch.distributed as dist

from model import parallel_state as mpu


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def get_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def get_world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process() -> bool:
    return get_rank() == 0


def setup(
    *,
    tensor_model_parallel_size: int = 1,
    pipeline_model_parallel_size: int = 1,
    sequence_parallel: bool = False,
) -> torch.device:
    """Initialise distributed training and model-parallel groups."""
    if is_distributed():
        local_rank = get_local_rank()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            backend = "nccl"
            device = torch.device("cuda", local_rank)
        else:
            backend = "gloo"
            device = torch.device("cpu")
        dist.init_process_group(backend=backend)
        if (
            tensor_model_parallel_size > 1
            or pipeline_model_parallel_size > 1
            or sequence_parallel
        ):
            mpu.initialize_model_parallel(
                tensor_model_parallel_size,
                pipeline_model_parallel_size,
                sequence_parallel=sequence_parallel,
            )
        return device

    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def cleanup() -> None:
    if mpu.model_parallel_is_initialized():
        mpu.destroy_model_parallel()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def get_data_parallel_rank() -> int:
    if mpu.model_parallel_is_initialized():
        return mpu.get_data_parallel_rank()
    return get_rank()


def get_data_parallel_world_size() -> int:
    if mpu.model_parallel_is_initialized():
        return mpu.get_data_parallel_world_size()
    return get_world_size()


def get_pipeline_model_parallel_world_size() -> int:
    if mpu.model_parallel_is_initialized():
        return mpu.get_pipeline_model_parallel_world_size()
    return 1


def is_pipeline_last_stage() -> bool:
    if mpu.model_parallel_is_initialized():
        return mpu.is_pipeline_last_stage()
    return True


def all_reduce_mean(tensor: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized():
        if group is None and mpu.model_parallel_is_initialized():
            group = mpu.get_data_parallel_group()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
        size = dist.get_world_size(group) if group is not None else dist.get_world_size()
        tensor /= size
    return tensor


def verify_initial_parameter_consistency(model: torch.nn.Module) -> None:
    """Assert that params which *must* match across ranks actually do.

    Because :func:`model.random.model_parallel_manual_seed` seeds the RNG streams
    *before* the model is built, initialization is consistent **by construction**:
    replicated params are drawn from the shared default stream (identical on every
    rank) and sharded weights from the tp-rank-offset stream (identical across DP
    replicas at the same TP rank, distinct across a TP group). Rather than silently
    *repair* the weights with a broadcast, this function *verifies* that contract —
    a mismatch means a real seeding/init bug, so we raise instead of masking it.

    Two invariants are checked, each by broadcasting the group source's copy into a
    scratch tensor and comparing bit-for-bit against the local param:

      1. **DP** — *every* param is identical across the data-parallel group (the
         standard DDP invariant; this includes sharded weights, which must agree
         across replicas at the same TP rank).
      2. **TP** — the *replicated* params (token embedding, LayerNorms,
         row-parallel biases) are identical across the tensor-parallel group. The
         column-/row-parallel *shards* are expected to differ and are skipped.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return

    from model.tp_layers import ColumnParallelLinear, RowParallelLinear

    rank = dist.get_rank()
    mp_ready = mpu.model_parallel_is_initialized()

    def _assert_matches_src(param, name, src, group, axis):
        """Broadcast ``src``'s copy of ``param`` and assert this rank equals it."""
        ref = param.data.clone()
        dist.broadcast(ref, src=src, group=group)
        if not torch.equal(param.data, ref):
            max_diff = (param.data.float() - ref.float()).abs().max().item()
            raise RuntimeError(
                f"[verify] parameter '{name}' differs across the {axis} group "
                f"(rank {rank}, src {src}, max|delta|={max_diff:.3e}). Initialization "
                f"is not consistent — check model_parallel_manual_seed() / seeding order."
            )

    # --- 1. DP: every param identical across data-parallel replicas ---------- #
    dp_size = get_data_parallel_world_size()
    if dp_size > 1:
        if mp_ready:
            dp_group = mpu.get_data_parallel_group()
            tp_size = mpu.get_tensor_model_parallel_world_size()
            # DP-group members are strided by tp_size; its first rank is:
            dp_src = rank - mpu.get_data_parallel_rank() * tp_size
        else:
            # Pure data parallelism (mpu never initialized): the DP group is the
            # whole world and rank 0 is its source.
            dp_group = dist.group.WORLD
            dp_src = 0
        for name, param in model.named_parameters():
            _assert_matches_src(param, name, dp_src, dp_group, "DP")
        if is_main_process():
            print(f"[verify] initial params identical across the DP group (size {dp_size})", flush=True)

    # --- 2. TP: replicated params identical across the tensor-parallel group -- #
    if mp_ready and mpu.get_tensor_model_parallel_world_size() > 1:
        tp_group = mpu.get_tensor_model_parallel_group()
        # TP ranks are consecutive, so the group's first rank is:
        tp_src = rank - mpu.get_tensor_model_parallel_rank()
        checked = 0
        for module_name, module in model.named_modules():
            if isinstance(module, ColumnParallelLinear):
                continue  # weight + bias are sharded along the output dim
            if isinstance(module, RowParallelLinear):
                if module.bias is not None:  # weight is sharded; the bias is replicated
                    _assert_matches_src(module.bias, f"{module_name}.bias", tp_src, tp_group, "TP")
                    checked += 1
                continue
            # Everything else holds only replicated params (embedding, LayerNorm,
            # ...); recurse=False so each param is checked once.
            for pname, param in module.named_parameters(recurse=False):
                # A module can hold both kinds at once — GroupedExperts stacks
                # column-parallel, row-parallel, and replicated tensors side by
                # side — so shards flag themselves instead of being inferred
                # from the module type. They are meant to differ across TP.
                if getattr(param, "tensor_model_parallel", False):
                    continue
                name = f"{module_name}.{pname}" if module_name else pname
                _assert_matches_src(param, name, tp_src, tp_group, "TP")
                checked += 1
        if is_main_process():
            print(f"[verify] {checked} replicated params identical across the TP group", flush=True)


def _data_parallel_group() -> dist.ProcessGroup:
    """The group gradients are averaged over, with or without model parallelism."""
    if mpu.model_parallel_is_initialized():
        return mpu.get_data_parallel_group()
    return dist.group.WORLD


def _sync_gradients_serial(model: torch.nn.Module, **_options) -> None:
    """One all-reduce per gradient tensor — the reference implementation.

    Obviously correct and obviously slow, in two independent ways. It pays
    NCCL's per-collective fixed cost (tens of microseconds, and *flat* in
    message size) once per parameter, which dominates for the many small tensors
    in this model — a LayerNorm weight is ``d_model`` floats. And it runs
    entirely between backward and the optimizer step, so the GPU does no math
    for its whole duration. Faster impls attack those two separately; this one
    stays as the thing they are checked against.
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


_warned_no_coalescing = False


def _coalescing_manager_or_none():
    """``dist._coalescing_manager`` if this torch has it, else ``None`` once warned.

    It is a private API. It has been there since torch 2.0 and is what DDP's own
    bucket reduction uses, but a performance option should not be able to turn a
    torch upgrade into an import error, so a missing one degrades to ``serial``.
    """
    global _warned_no_coalescing
    manager = getattr(dist, "_coalescing_manager", None)
    if manager is None and not _warned_no_coalescing:
        _warned_no_coalescing = True
        print(
            f"[grad-sync] torch {torch.__version__} has no dist._coalescing_manager; "
            "falling back to the serial gradient all-reduce.",
            flush=True,
        )
    return manager


def _sync_sequence_parallel_grads(model: torch.nn.Module) -> None:
    """Sum the replicated LayerNorm gradients across the tensor-parallel group.

    Under sequence parallelism a :class:`SequenceParallelLayerNorm`'s weight is
    *replicated* across the TP group, but each rank only sees its shard of the
    sequence, so each holds a partial gradient that has to be summed over TP on
    top of the DP average. Sharded weights need nothing of the kind — they are
    genuinely different parameters on each rank.

    Shared by every impl from ``coalesced`` onward so that comparing two of them
    isolates the change to the *data-parallel* reduce. Stage 6 folds this into
    the buckets, at which point it goes away.
    """
    if not mpu.sequence_parallel_is_enabled():
        return

    tp_group = mpu.get_tensor_model_parallel_group()
    grads = [
        param.grad
        for param in model.parameters_for_sequence_parallel_allreduce()
        if param.grad is not None
    ]
    if not grads:
        return

    coalescing_manager = _coalescing_manager_or_none()
    if coalescing_manager is None:
        for grad in grads:
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=tp_group)
        return

    with coalescing_manager(group=tp_group, async_ops=False):
        for grad in grads:
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=tp_group)


def _sync_gradients_coalesced(model: torch.nn.Module, **_options) -> None:
    """The same collectives as ``serial``, issued as one batch per process group.

    ``_coalescing_manager`` intercepts the all-reduces enqueued inside it and
    hands the whole list to ``allreduce_coalesced``, which issues them within a
    single NCCL group. NCCL's fixed per-collective cost is then paid once rather
    than once per parameter, and that cost is the dominant term here: it is flat
    in message size, and most of this model's gradients are a few kilobytes.
    ``torch._foreach_div_`` does the same for the averaging — one multi-tensor
    kernel instead of a ``div_`` launch per parameter.

    What this does *not* fix is that the messages are still separate and still
    small, so the wire is still mostly idle, and that the whole thing still runs
    between backward and the optimizer with no compute to hide behind. Those
    need flat buckets and autograd hooks respectively.

    Coalescing is per process group, so the sequence-parallel reduce over TP
    gets its own block — the DP and TP collectives cannot share one.
    """
    coalescing_manager = _coalescing_manager_or_none()
    if coalescing_manager is None:
        _sync_gradients_serial(model)
        return

    dp_group = _data_parallel_group()
    dp_size = get_data_parallel_world_size()

    # Materialize the list: the manager replays it after the block exits, so it
    # must not be a generator, and an *empty* list would leave the manager with
    # no work to wait on.
    grads = [param.grad for param in model.parameters() if param.grad is not None]
    if grads:
        with coalescing_manager(group=dp_group, async_ops=False):
            for grad in grads:
                dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=dp_group)
        torch._foreach_div_(grads, dp_size)

    _sync_sequence_parallel_grads(model)


# --------------------------------------------------------------------------- #
# Flat gradient buckets
# --------------------------------------------------------------------------- #
DEFAULT_GRAD_BUCKET_SIZE_MB = 25


class _GradBucket:
    """One contiguous buffer and the gradients packed into it."""

    def __init__(
        self,
        names: list[str],
        params: list[torch.nn.Parameter],
        needs_tp_sum: bool = False,
    ) -> None:
        self.names = names
        self.params = params
        # True for the replicated LayerNorms under sequence parallelism, whose
        # gradients need a TP sum on top of the DP average. Kept as a property
        # of the bucket so the extra collective is one reduce over one buffer.
        self.needs_tp_sum = needs_tp_sum
        numel = sum(param.numel() for param in params)
        first = params[0]
        self.flat = torch.zeros(numel, dtype=first.dtype, device=first.device)
        # Built once: the buffer is persistent, so the views into it are too.
        # Stage 3 hands these straight to ``param.grad`` and the copies below
        # disappear; here they are only the pack/unpack destinations.
        self.views: list[torch.Tensor] = []
        offset = 0
        for param in params:
            self.views.append(
                self.flat.narrow(0, offset, param.numel()).view_as(param)
            )
            offset += param.numel()

        # Overlap bookkeeping, reset once per step. ``pending`` counts the
        # gradients still to be accumulated; when it reaches zero the buffer is
        # final and can be reduced. ``work`` is the in-flight collective.
        self.pending = 0
        self.work: dist.Work | None = None

    @property
    def nbytes(self) -> int:
        return self.flat.numel() * self.flat.element_size()

    def grads(self) -> list[torch.Tensor]:
        """This bucket's gradients, in bucket order."""
        grads = []
        for name, param in zip(self.names, self.params):
            if param.grad is None:
                # Deliberately fatal rather than skipped. Skipping is harmless
                # here, but the same parameter would stall a bucket's
                # completion counter once stage 4 fires collectives from
                # autograd hooks, and a collective that is never issued is a
                # cross-rank hang rather than an error anyone can read.
                raise RuntimeError(
                    f"bucketed grad-sync: parameter '{name}' has no gradient. "
                    "Every bucketed parameter must receive one on every step; "
                    "exclude it with requires_grad=False if it is meant to be "
                    "frozen."
                )
            grads.append(param.grad)
        return grads


class GradientBuckets:
    """A fixed partition of this rank's gradients into contiguous buffers.

    One all-reduce of a 25 MB buffer moves the same bytes as a hundred
    all-reduces of 250 KB buffers, but it is the only one of the two that gets
    anywhere near link bandwidth: NCCL's ring and tree algorithms need a message
    large enough to keep every channel busy. ``coalesced`` already pays NCCL's
    fixed cost only once; flattening is what makes the transfer itself efficient.

    Built once per model and reused, because the partition depends only on
    parameter shapes and dtypes, never on the gradient values.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        bucket_size_mb: int = DEFAULT_GRAD_BUCKET_SIZE_MB,
    ) -> None:
        self.bucket_size_mb = bucket_size_mb
        cap_bytes = bucket_size_mb * 1024 * 1024

        # Overlap state. The hooks are registered at most once and then stay
        # registered; ``overlap_enabled`` is what decides whether they do
        # anything, because the same bucket set is shared by every impl and a
        # hook that fired under ``serial`` would launch a stray collective.
        self._hooks_registered = False
        self.overlap_enabled = False
        self.dp_group: dist.ProcessGroup | None = None

        # Every gradient goes in a bucket, replicated LayerNorms included — they
        # need the same DP average as everything else. What they *also* need is
        # a TP sum, and that is why they are kept in buckets of their own: a
        # reduce over the tensor-parallel group must cover those gradients and
        # no others, so mixing them in with ordinary parameters would make the
        # extra collective impossible to express as a whole-buffer operation.
        # Segregated, it is one all-reduce over one contiguous buffer instead of
        # one per replicated tensor.
        #
        # Reverse order, because autograd produces gradients last-layer-first,
        # so the bucket built first is the one that fills first and can be
        # reduced while autograd is still working on the layers in front of it.
        #
        # Grouped by (dtype, device) so a buffer is never asked to hold two
        # element types. Today every gradient here is fp32 on one device, but a
        # flat buffer that silently assumed so would be a nasty surprise later.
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

        self.buckets: list[_GradBucket] = []
        for (_dtype, _device, needs_tp_sum), (names, params) in groups.items():
            current_names: list[str] = []
            current_params: list[torch.nn.Parameter] = []
            current_bytes = 0
            for name, param in zip(names, params):
                param_bytes = param.numel() * param.element_size()
                # A parameter larger than the cap gets a bucket to itself rather
                # than being split across two: the reduce is elementwise, so
                # splitting a gradient buys nothing and complicates the views.
                if current_params and current_bytes + param_bytes > cap_bytes:
                    self.buckets.append(
                        _GradBucket(current_names, current_params, needs_tp_sum)
                    )
                    current_names, current_params, current_bytes = [], [], 0
                current_names.append(name)
                current_params.append(param)
                current_bytes += param_bytes
            if current_params:
                self.buckets.append(
                    _GradBucket(current_names, current_params, needs_tp_sum)
                )

    @property
    def num_tensors(self) -> int:
        return sum(len(bucket.params) for bucket in self.buckets)

    def describe(self) -> str:
        total_mb = sum(bucket.nbytes for bucket in self.buckets) / 1024**2
        largest_mb = max((bucket.nbytes for bucket in self.buckets), default=0) / 1024**2
        msg = (
            f"[grad-sync] bucketed: {self.num_tensors} gradient tensors -> "
            f"{len(self.buckets)} buckets, {total_mb:.1f} MiB "
            f"(cap {self.bucket_size_mb} MiB, largest {largest_mb:.1f} MiB)"
        )
        tp_buckets = [bucket for bucket in self.buckets if bucket.needs_tp_sum]
        if tp_buckets:
            tensors = sum(len(bucket.params) for bucket in tp_buckets)
            kib = sum(bucket.nbytes for bucket in tp_buckets) / 1024
            msg += (
                f"; {len(tp_buckets)} of them hold the {tensors} replicated "
                f"tensors needing a TP sum ({kib:.1f} KiB)"
            )
        return msg

    def sum_sequence_parallel(self, tp_group: dist.ProcessGroup) -> None:
        """Sum the replicated-LayerNorm buckets across the tensor-parallel group.

        The bucket version of :func:`_sync_sequence_parallel_grads`: one reduce
        over one contiguous buffer rather than one per replicated tensor, for
        the same reason flattening beat coalescing for the DP reduce.

        Must run *after* the DP reduce has landed and never alongside it. Both
        write the same memory, so the two are ordered by the caller waiting on
        the DP collective first — which is also what keeps the arithmetic
        identical to ``serial``, where the DP average precedes the TP sum.
        """
        flats = [bucket.flat for bucket in self.buckets if bucket.needs_tp_sum]
        if not flats:
            return

        coalescing_manager = _coalescing_manager_or_none()
        if coalescing_manager is None or len(flats) == 1:
            for flat in flats:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=tp_group)
        else:
            with coalescing_manager(group=tp_group, async_ops=False):
                for flat in flats:
                    dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=tp_group)

    def _all_reduce_flats(self, dp_group: dist.ProcessGroup, dp_size: int) -> None:
        """One all-reduce per buffer, batched into a single group, then average."""
        flats = [bucket.flat for bucket in self.buckets]
        coalescing_manager = _coalescing_manager_or_none()
        if coalescing_manager is None:
            for flat in flats:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=dp_group)
        else:
            with coalescing_manager(group=dp_group, async_ops=False):
                for flat in flats:
                    dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=dp_group)
        torch._foreach_div_(flats, dp_size)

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

    def all_reduce_in_place(self, dp_group: dist.ProcessGroup, dp_size: int) -> None:
        """Reduce the buffers autograd already accumulated into."""
        self.assert_owns_grads()
        self._all_reduce_flats(dp_group, dp_size)

    # ---------------------------------------------------------------- #
    # Overlap: fire each bucket from an autograd hook during backward
    # ---------------------------------------------------------------- #
    def _make_hook(self, bucket: _GradBucket):
        """A post-accumulate-grad hook that reduces ``bucket`` once it is full."""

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

        return hook

    def _ensure_hooks(self) -> None:
        if self._hooks_registered:
            return
        for bucket in self.buckets:
            hook = self._make_hook(bucket)
            for param in bucket.params:
                param.register_post_accumulate_grad_hook(hook)
        self._hooks_registered = True

    def arm_overlap(self, dp_group: dist.ProcessGroup) -> None:
        """Let the hooks fire during the next backward."""
        self.dp_group = dp_group
        self._ensure_hooks()
        self.overlap_enabled = True

    def assert_all_launched(self) -> None:
        """Every bucket must have reached zero pending and fired.

        A bucket that never fires is the one failure mode here that is worse
        than wrong numbers: this rank would wait on a collective it never
        posted while its peers wait on one they did, and the job hangs with no
        output. Naming the stalled parameters at least gets a readable error out
        of one rank before the peers time out.
        """
        for bucket in self.buckets:
            if bucket.work is not None:
                continue
            stalled = [
                name
                for name, param in zip(bucket.names, bucket.params)
                if param.grad is None
            ]
            raise RuntimeError(
                "overlapped grad-sync: a bucket never fired its all-reduce "
                f"({bucket.pending} of {len(bucket.params)} gradients still "
                f"pending{', none for ' + ', '.join(stalled[:4]) if stalled else ''}). "
                "Either some parameter received no gradient, or backward ran "
                "without zero_gradients() having armed the hooks first."
            )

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

    # ---------------------------------------------------------------- #
    # Gradient *ownership*: param.grad as a view into the flat buffer
    # ---------------------------------------------------------------- #
    def attach_views(self) -> None:
        """Point every ``param.grad`` at its slice of its bucket's buffer.

        ``AccumulateGrad`` adds into an existing ``.grad`` of matching shape
        instead of replacing it, so once a parameter's gradient *is* a view the
        next backward writes through it into the flat buffer, and there is
        nothing left to pack.

        Re-run on every step rather than once. Any ``zero_grad(set_to_none=True)``
        anywhere — the trainer, a tool, a bare ``model.zero_grad()`` — drops the
        views, and re-pointing a few dozen attributes costs nothing next to the
        class of bug where autograd quietly writes somewhere the all-reduce never
        reads.
        """
        for bucket in self.buckets:
            for param, view in zip(bucket.params, bucket.views):
                param.grad = view

    def zero_grad(self, overlap: bool = False) -> None:
        """Clear the gradients in place, leaving the views attached.

        The replacement for ``optimizer.zero_grad(set_to_none=True)`` when the
        buckets own the gradients: dropping the views would send the next
        backward's output to freshly allocated tensors that the all-reduce never
        sees.

        Also the per-step reset for the overlap counters, which is why it has to
        run *before* backward rather than after the optimizer step.
        """
        torch._foreach_zero_([bucket.flat for bucket in self.buckets])
        self.attach_views()
        for bucket in self.buckets:
            bucket.pending = len(bucket.params)
            bucket.work = None
        self.overlap_enabled = False
        if overlap:
            self.arm_overlap(_data_parallel_group())

    def assert_owns_grads(self) -> None:
        """Verify autograd really did accumulate into the buckets.

        One pointer comparison per tensor, and worth every one of them. If some
        gradient was reset to a fresh tensor — ``optimizer.zero_grad()`` instead
        of :func:`zero_gradients`, a checkpoint-load path, a tool — then the
        buffer this impl reduces holds whatever was left in it, the optimizer
        reads a gradient that was never averaged, and without this check nothing
        anywhere raises: the replicas simply drift apart.
        """
        for bucket in self.buckets:
            for name, param, view in zip(bucket.names, bucket.params, bucket.views):
                if param.grad is None or param.grad.data_ptr() != view.data_ptr():
                    raise RuntimeError(
                        f"bucketed grad-sync: parameter '{name}' does not hold "
                        "its bucket view, so autograd did not accumulate into "
                        "the bucket. Gradients must be cleared with "
                        "zero_gradients(model, optimizer, impl=...) rather than "
                        "optimizer.zero_grad()."
                    )


# Keyed weakly so a discarded model does not pin its buffers (and so nothing is
# written onto the model itself, which would show up in state_dict tooling).
_grad_bucket_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _get_grad_buckets(model: torch.nn.Module, bucket_size_mb: int) -> GradientBuckets:
    buckets = _grad_bucket_cache.get(model)
    if buckets is None or buckets.bucket_size_mb != bucket_size_mb:
        buckets = GradientBuckets(model, bucket_size_mb)
        _grad_bucket_cache[model] = buckets
        if is_main_process():
            print(buckets.describe(), flush=True)
    return buckets


def _sync_gradients_bucketed(
    model: torch.nn.Module,
    *,
    bucket_size_mb: int = DEFAULT_GRAD_BUCKET_SIZE_MB,
    **_options,
) -> None:
    """Flatten the gradients into a few large buffers, then reduce those.

    ``coalesced`` stopped paying NCCL's fixed cost 90 times a step, but it still
    hands the wire 72 separate small messages. This copies them into a handful
    of contiguous buffers first, so the transfer is a few large messages that
    can actually saturate the link.

    The copies are pure overhead and are the price of leaving autograd alone:
    the gradients live wherever ``AccumulateGrad`` put them, so getting them
    into one buffer means moving them, twice. Stage 3 removes both copies by
    pointing ``param.grad`` at the bucket in the first place, which also removes
    the extra gradient-sized allocation this impl holds.
    """
    buckets = _get_grad_buckets(model, bucket_size_mb)
    buckets.all_reduce_copying(_data_parallel_group(), get_data_parallel_world_size())
    _sync_sequence_parallel_grads(model)


def _sync_gradients_bucketed_views(
    model: torch.nn.Module,
    *,
    bucket_size_mb: int = DEFAULT_GRAD_BUCKET_SIZE_MB,
    **_options,
) -> None:
    """Reduce the buffers autograd wrote into — no packing step at all.

    ``bucketed`` earns its contiguous buffers by copying every gradient in and
    back out again, which costs a second full copy of the gradients in memory
    (+25% on this model's weights-plus-optimizer footprint) and roughly 0.9 GB
    of HBM traffic per step. Both disappear if the bucket is the gradient's
    *home* rather than a staging area: ``param.grad`` becomes a view into the
    flat buffer and ``AccumulateGrad`` writes there directly.

    The one thing given up is that gradients can no longer be *stolen*. With
    ``set_to_none=True``, autograd hands the first incoming gradient straight to
    ``param.grad`` at no cost; with a buffer already sitting there it must add
    into it instead. That is one extra read-modify-write per gradient, traded
    against the two full copies it removes.

    This is the arrangement :class:`~torch.nn.parallel.DistributedDataParallel`
    uses, and it is the prerequisite for stage 4: a bucket whose contents are
    final the moment its last gradient is accumulated can be reduced from an
    autograd hook *during* backward, whereas a packing step could only ever run
    once backward had finished.
    """
    buckets = _get_grad_buckets(model, bucket_size_mb)
    buckets.all_reduce_in_place(_data_parallel_group(), get_data_parallel_world_size())
    _sync_sequence_parallel_grads(model)


def _sync_gradients_overlapped(
    model: torch.nn.Module,
    *,
    bucket_size_mb: int = DEFAULT_GRAD_BUCKET_SIZE_MB,
    **_options,
) -> None:
    """Wait for reduces that backward already started — the sync itself is empty.

    Everything up to here made the collectives *cheaper*. This is the one that
    makes them *free*, by moving them off the critical path entirely. Each
    parameter carries a post-accumulate-grad hook that decrements its bucket's
    pending count; when a bucket hits zero its contents are final, so its
    all-reduce is launched right there, while autograd is still working on the
    layers in front of it. By the time backward returns, most of the traffic has
    already happened on NCCL's stream alongside the backward kernels.

    What is left for this function is to wait and average, so the ``grad-sync``
    range collapses to however much of the *last* bucket could not be hidden —
    and that bucket is the first layer's, whose gradient is by definition the
    last one backward produces.

    Two requirements, both inherited rather than new. The gradients must live in
    the buckets already (stage 3), or a bucket would not be final when its last
    hook fires. And the hooks must be armed by :func:`zero_gradients` before
    backward, since there is nowhere else to reset the per-step counters.
    """
    buckets = _get_grad_buckets(model, bucket_size_mb)
    buckets.finish_overlapped(get_data_parallel_world_size())
    # Still after the DP reduce, and still serialised against it: the TP sum
    # reads the same memory the all-reduce just wrote, so it has to wait for
    # finish_overlapped() above. Stage 6 folds it into the buckets.
    _sync_sequence_parallel_grads(model)


def _sync_gradients_fused(
    model: torch.nn.Module,
    *,
    bucket_size_mb: int = DEFAULT_GRAD_BUCKET_SIZE_MB,
    **_options,
) -> None:
    """``overlapped``, with the sequence-parallel TP sum folded into the buckets.

    The last loop over individual parameters. Every impl since ``coalesced`` has
    finished by walking the replicated LayerNorms and reducing each gradient
    across TP — on this model 18 tensors of 2 KB each, which is precisely the
    latency-bound shape the whole exercise has been eliminating everywhere else.
    Because those parameters now sit in buckets of their own, the same sum is
    one all-reduce over one contiguous buffer.

    The ordering requirement is unchanged and is the reason this bucket is not
    special-cased out of the overlap: its DP reduce is hook-fired during
    backward like any other, and the TP sum simply runs after
    ``finish_overlapped`` has waited on it. Two reduces over different groups
    against the same memory must be serialised, and that wait is what serialises
    them.
    """
    buckets = _get_grad_buckets(model, bucket_size_mb)
    buckets.finish_overlapped(get_data_parallel_world_size())
    if mpu.sequence_parallel_is_enabled():
        buckets.sum_sequence_parallel(mpu.get_tensor_model_parallel_group())


# Ways of issuing the gradient collectives, in the order they were added.
# "serial" is the reference: every other entry is a pure *performance* change
# and must produce the same gradients to within reduction-order noise, which is
# what tools/check_grad_sync.py exists to demonstrate. Derived rather than
# written out so the CLI choices and the dispatch cannot drift apart.
#
# Every impl is handed the full option set and ignores the parts it has no use
# for, which keeps the dispatch a single call as later stages add knobs.
_GRAD_SYNC_IMPLS = {
    "serial": _sync_gradients_serial,
    "coalesced": _sync_gradients_coalesced,
    "bucketed": _sync_gradients_bucketed,
    "bucketed-views": _sync_gradients_bucketed_views,
    "overlapped": _sync_gradients_overlapped,
    "fused": _sync_gradients_fused,
}
GRAD_SYNC_IMPLS = tuple(_GRAD_SYNC_IMPLS)

# Impls that issue their collectives *during* backward instead of after it.
# They need their hooks armed before backward runs, and they cannot be timed by
# calling sync_gradients() on its own — the work is already done by then.
GRAD_SYNC_OVERLAP_IMPLS = ("overlapped", "fused")

# Impls whose buckets *own* the gradients: ``param.grad`` is a view into a flat
# buffer rather than a tensor of its own. Anything that clears gradients has to
# know, because the usual ``set_to_none=True`` would detach the views and send
# the next backward somewhere the all-reduce never looks.
_GRAD_OWNING_IMPLS = ("bucketed-views",) + GRAD_SYNC_OVERLAP_IMPLS


def resolve_grad_sync_impl(impl: str, *, backward_passes_per_step: int = 1) -> str:
    """Downgrade an impl the current configuration cannot support, loudly.

    An overlapping impl fires a bucket the moment its pending count drains,
    which assumes each parameter accumulates exactly once per optimizer step.
    Run more than one backward per step — the pipeline schedule does one per
    micro-batch — and the first firing would reduce a *partial* gradient, then
    later micro-batches would keep adding into a buffer that has already been
    averaged. Lifting the restriction means counting accumulations rather than
    parameters; until something does, pipelined runs keep the bucketing and lose
    only the overlap.
    """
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


def grad_buckets_for_impl(
    model: torch.nn.Module,
    impl: str,
    bucket_size_mb: int = DEFAULT_GRAD_BUCKET_SIZE_MB,
) -> GradientBuckets | None:
    """The buckets that own ``model``'s gradients under ``impl``, or ``None``.

    ``None`` means the gradients live wherever autograd put them and the normal
    ``zero_grad`` rules apply.
    """
    if impl not in _GRAD_OWNING_IMPLS:
        return None
    return _get_grad_buckets(model, bucket_size_mb)


def zero_gradients(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    impl: str = "serial",
    *,
    bucket_size_mb: int = DEFAULT_GRAD_BUCKET_SIZE_MB,
) -> None:
    """Clear the gradients for the next step, wherever this impl keeps them.

    ``optimizer.zero_grad(set_to_none=True)`` is the right default and stays the
    default: freeing the gradient tensors lets autograd *steal* the first
    incoming gradient rather than add to a zeroed buffer, and it keeps peak
    memory down between steps. It is simply wrong for an impl that reduces flat
    buffers in place, which needs the buffers zeroed and the views kept.
    """
    buckets = grad_buckets_for_impl(model, impl, bucket_size_mb)
    if buckets is None:
        optimizer.zero_grad(set_to_none=True)
    else:
        buckets.zero_grad(overlap=impl in GRAD_SYNC_OVERLAP_IMPLS)


def clip_grad_norm(
    model: torch.nn.Module,
    max_norm: float,
    impl: str = "serial",
    *,
    bucket_size_mb: int = DEFAULT_GRAD_BUCKET_SIZE_MB,
    from_buckets: bool = False,
) -> torch.Tensor:
    """Clip by global gradient norm, over the flat buffers where they exist.

    Once the gradients are contiguous, clipping them one parameter at a time is
    the same mistake the gradient sync started out making. This is a smaller
    version of it: ``torch.nn.utils.clip_grad_norm_`` already batches its work
    through ``_foreach_norm`` and ``_foreach_mul_``, so there is no launch-count
    collapse to be had — but it still visits 72 tensors where 6 whole buffers
    would do, and the rescale still writes 72 tensors instead of 6.

    Falls back to the stock implementation whenever the chosen impl does not own
    the gradients, since there is then no flat buffer to read.

    Two things this deliberately does not change. The norm is **this rank's**,
    exactly as the stock call computes it: under tensor parallelism each rank
    sees only its own shards, so neither version is the true norm of the whole
    model. And the reduction order differs from summing per-parameter norms, so
    the clip coefficient — and therefore the weights — will differ in the last
    bits. That is the one place in this whole sequence where the result is not
    expected to match ``serial`` to within reduction-order noise on the
    *gradients*, because the difference lands on the update instead.
    """
    buckets = (
        grad_buckets_for_impl(model, impl, bucket_size_mb) if from_buckets else None
    )
    if buckets is None:
        return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

    buckets.assert_owns_grads()
    flats = [bucket.flat for bucket in buckets.buckets]
    total_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(flats)))
    # Same shape as the stock implementation, clamp included: a gradient norm
    # under the threshold must be left alone, not scaled *up* toward it.
    clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    torch._foreach_mul_(flats, clip_coef)
    return total_norm


def sync_gradients(
    model: torch.nn.Module,
    impl: str = "serial",
    *,
    bucket_size_mb: int = DEFAULT_GRAD_BUCKET_SIZE_MB,
) -> None:
    """Average grads across DP; sum replicated-weight grads across TP when using SP.

    ``impl`` (one of :data:`GRAD_SYNC_IMPLS`) picks *how* the collectives are
    issued. The arithmetic is the same for every choice — only the number, size
    and placement of the all-reduces differ.
    """
    if not dist.is_available() or not dist.is_initialized():
        return

    try:
        run = _GRAD_SYNC_IMPLS[impl]
    except KeyError:
        raise ValueError(
            f"unknown grad-sync impl {impl!r}; expected one of {GRAD_SYNC_IMPLS}"
        ) from None
    run(model, bucket_size_mb=bucket_size_mb)
