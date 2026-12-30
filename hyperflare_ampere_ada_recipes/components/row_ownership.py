# SPDX-License-Identifier: Apache-2.0
"""Prepare exact candidate transport and byte-preserving row-owner broadcasts."""

from dataclasses import dataclass
import inspect
import itertools
import sys
import weakref

import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl
from b12x.comm import pcie
from b12x.preparation import (
    CollectiveRequirement,
    FixedMemoryRequirements,
    MemoryRequirements,
    PersistentMemory,
    PreparedCall,
    custom_plan,
    make_fixed_contract,
)

from hyperflare_ampere_ada_recipes.components.collectives import (
    PreparedAllReduce,
    _ACTIVE_CAPTURE_DEPTH as _ACTIVE_CAPTURE_DEPTH,
    _capture_accepts_stream as _capture_accepts_stream,
    _row_shard_capacity_bytes,
    _run_sm_p2p_all_gather as _run_owned_row_allgather,
    _runtime_in_capture_context as _runtime_in_capture_context,
    _sm_p2p_all_gather,
    enter_runtime_capture as enter_runtime_capture,
    row_shard_surfaces,
)
from ignition.preparation.tuning import declare, register_finalizer

_OWNERS = weakref.WeakValueDictionary()
_HANDLES = itertools.count()
_AG_OWNERS = weakref.WeakValueDictionary()
_AG_HANDLES = itertools.count()


@dataclass(frozen=True)
class _OwnedRowAllGatherQuery:
    rank: int
    world_size: int
    rows: int
    owner_rows: int
    cols: int
    dtype: str
    shard_capacity: int
    threads: int = 0


@dataclass(frozen=True)
class _OwnedRowAllGatherState:
    runtime: object


_OWNED_ROW_ALLGATHER_CONTRACT = make_fixed_contract(
    component_id="comm.pcie.sm_p2p_owned_row_allgather",
    query_type=_OwnedRowAllGatherQuery,
    backend="sm_p2p",
)


def _is_concrete_tensor(tensor: torch.Tensor) -> bool:
    """Return True when ``tensor`` is concrete (not compiling, proxied, fake, or meta)."""
    return (
        not torch.compiler.is_compiling()
        and get_proxy_mode() is None
        and not isinstance(tensor, FakeTensor)
        and not getattr(tensor, "is_meta", False)
    )


def _sm_p2p_allgather_cls():
    return getattr(pcie, "SmP2PAllGather", None) or getattr(pcie, "PCIeSmP2PAllGather", None)


def _dcp_kv_reconstruct_cls():
    cls = getattr(pcie, "DcpKvReconstruct", None) or getattr(pcie, "PCIeDCPKVReconstruct", None)
    if cls is not None:
        return cls
    mod = sys.modules.get("b12x.comm.pcie.pcie_dcp_kv_reconstruct")
    return None if mod is None else getattr(mod, "PCIeDCPKVReconstruct", None)


def _is_sm_p2p_allgather_runtime(runtime) -> bool:
    """Return True when ``runtime`` exposes the ``SmP2PAllGather`` surface (never ``DmaAllReduce``)."""
    if runtime is None:
        return False
    dma_cls = getattr(pcie, "DmaAllReduce", None)
    if dma_cls is not None and isinstance(runtime, dma_cls):
        return False
    ag_fn = getattr(runtime, "all_gather_to_dst", None)
    if not callable(ag_fn):
        return False
    try:
        params = inspect.signature(ag_fn).parameters
    except (TypeError, ValueError):
        return False
    if "out" not in params:
        return False
    plan_param = params.get("plan")
    if plan_param is not None and plan_param.default is inspect.Parameter.empty:
        return False
    return True


def _owned_allgather_shard_capacity(runtime) -> int | None:
    """Return verified positive per-rank shard byte capacity, or ``None`` if unavailable."""
    world = getattr(runtime, "world_size", None)
    if isinstance(world, bool) or not isinstance(world, int) or world <= 0:
        return None
    caps: list[int] = []
    shard_cap = getattr(runtime, "shard_capacity", None)
    if shard_cap is not None:
        if isinstance(shard_cap, bool) or not isinstance(shard_cap, int) or shard_cap <= 0:
            return None
        caps.append(shard_cap)
    if row_shard_surfaces(runtime):
        total_cap = _row_shard_capacity_bytes(runtime)
        if isinstance(total_cap, int) and not isinstance(total_cap, bool) and total_cap > 0:
            caps.append(total_cap // world)
    return min(caps) if caps else None


def _owned_row_allgather_runtime_error(
    runtime,
    *,
    shard_bytes: int,
    expected_world: int | None = None,
    expected_rank: int | None = None,
) -> tuple[str | None, int | None]:
    """Validate ``SmP2PAllGather`` runtime capability, rank geometry, alignment, and capacity."""
    if not _is_sm_p2p_allgather_runtime(runtime):
        return (
            "owned-row allgather requires an SmP2PAllGather-compatible runtime "
            "(exposing plan-optional all_gather_to_dst)",
            None,
        )
    world = getattr(runtime, "world_size", None)
    if isinstance(world, bool) or not isinstance(world, int) or world <= 0:
        return (f"owned-row allgather requires a positive integer runtime world_size, got {world!r}", None)
    rank = getattr(runtime, "rank", None)
    if isinstance(rank, bool) or not isinstance(rank, int) or not (0 <= rank < world):
        return (f"owned-row allgather requires a valid runtime rank in [0, {world}), got {rank!r}", None)
    if expected_world is not None and world != expected_world:
        return (
            f"owned-row allgather runtime world_size ({world}) must match owner world_size ({expected_world})",
            None,
        )
    if expected_rank is not None and rank != expected_rank:
        return (
            f"owned-row allgather runtime rank ({rank}) must match owner rank ({expected_rank})",
            None,
        )
    if shard_bytes <= 0 or shard_bytes % 16 != 0:
        return (
            f"owned-row allgather shard bytes ({shard_bytes}) must be a positive multiple of 16",
            None,
        )
    shard_cap = _owned_allgather_shard_capacity(runtime)
    if shard_cap is None:
        return ("owned-row allgather runtime must expose a positive integer shard_capacity", None)
    if shard_bytes > shard_cap:
        return (
            f"owned-row allgather shard bytes ({shard_bytes}) exceeds runtime shard_capacity ({shard_cap})",
            None,
        )
    for cls in (_sm_p2p_allgather_cls(), _dcp_kv_reconstruct_cls()):
        if cls is not None and isinstance(runtime, cls) and not hasattr(runtime, "_capture_context_depth"):
            return (
                f"{cls.__name__} is missing capture-state attribute '_capture_context_depth'; "
                "cannot safely decide whether to enter runtime.capture()",
                None,
            )
    return (None, shard_cap)


def _validate_owned_row_allgather_runtime(
    runtime,
    *,
    shard_bytes: int,
    expected_world: int | None = None,
    expected_rank: int | None = None,
) -> int:
    """Validate an ``SmP2PAllGather`` runtime for a given shard byte size and return ``shard_capacity``."""
    error, shard_cap = _owned_row_allgather_runtime_error(
        runtime,
        shard_bytes=shard_bytes,
        expected_world=expected_world,
        expected_rank=expected_rank,
    )
    if error is not None:
        raise ValueError(error)
    assert shard_cap is not None
    return shard_cap


def _owned_row_allgather_tensors_error(
    source,
    runtime,
    *,
    output=None,
) -> tuple[str | None, int | None]:
    """Validate runtime and tensor geometry/alignment for owned-row all-gather."""
    if source is None or source.ndim != 2 or min(source.shape) <= 0 or not source.is_contiguous():
        return ("owned-row allgather requires contiguous matching row partitions", None)
    shard_bytes = int(source.numel()) * int(source.element_size())
    error, shard_cap = _owned_row_allgather_runtime_error(runtime, shard_bytes=shard_bytes)
    if error is not None:
        return (error, None)
    world = int(runtime.world_size)
    if output is not None and (
        output.ndim != 2
        or min(output.shape) <= 0
        or source.shape != (-(-output.shape[0] // world), output.shape[1])
        or source.dtype != output.dtype
        or source.device != output.device
        or not output.is_contiguous()
    ):
        return ("owned-row allgather requires contiguous matching row partitions", None)
    if torch.device(source.device).type == "cuda" and _is_concrete_tensor(source):
        if (int(source.data_ptr()) % 16) != 0:
            return ("owned-row allgather requires 16-byte aligned CUDA source pointer", None)
        if output is not None and _is_concrete_tensor(output) and (int(output.data_ptr()) % 16) != 0:
            return ("owned-row allgather requires 16-byte aligned CUDA output pointer", None)
    return (None, shard_cap)


def _owned_row_allgather_collective(
    runtime, *, key: str, device, require_group: bool
) -> CollectiveRequirement:
    """Resolve collective ranks from the runtime's process group.

    Coordinated sessions and CUDA runtimes require an established process group
    whose size matches ``runtime.world_size``; synthesizing ``range(world_size)``
    is restricted to uninitialized single-process CPU test doubles.
    """
    group = getattr(runtime, "group", None) or getattr(runtime, "exchange_group", None)
    world = int(runtime.world_size)
    if group is not None:
        ranks = tuple(int(r) for r in dist.get_process_group_ranks(group))
        if len(ranks) != world:
            raise ValueError(
                f"owned-row allgather process group size ({len(ranks)}) must match "
                f"runtime world_size ({world})"
            )
    elif require_group or torch.device(device).type == "cuda":
        raise ValueError("owned-row allgather requires a runtime with an established process group")
    else:
        ranks = tuple(range(world))
    return CollectiveRequirement(key=key, ranks=ranks)


def _owned_row_allgather_plan(
    runtime,
    *,
    rows: int,
    owner_rows: int,
    cols: int,
    dtype: torch.dtype,
    shard_capacity: int,
    device,
):
    threads = int(getattr(runtime, "threads", 0) or 0)
    query = _OwnedRowAllGatherQuery(
        rank=int(runtime.rank),
        world_size=int(runtime.world_size),
        rows=int(rows),
        owner_rows=int(owner_rows),
        cols=int(cols),
        dtype=str(dtype),
        shard_capacity=int(shard_capacity),
        threads=threads,
    )
    slab_bytes = getattr(runtime, "slab_bytes", 0)
    persistent = (
        (
            PersistentMemory(
                ("comm.pcie.sm_p2p_owned_row_allgather", id(runtime), "slab"),
                int(slab_bytes),
                int(slab_bytes),
            ),
        )
        if isinstance(slab_bytes, int) and not isinstance(slab_bytes, bool) and slab_bytes > 0
        else ()
    )
    memory = FixedMemoryRequirements(MemoryRequirements(persistent=persistent))
    return custom_plan(
        contract=_OWNED_ROW_ALLGATHER_CONTRACT,
        query=query,
        compile_jobs=lambda _config, _detected: (),
        memory_requirements=memory,
        materialize=lambda _selection, _detected: _OwnedRowAllGatherState(runtime=runtime),
        device=device,
    )


@torch.library.custom_op("flare::owned_row_allgather", mutates_args=("out",))
def _owned_row_allgather_op(
    source: torch.Tensor,
    out: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    if source.is_cuda and _is_concrete_tensor(source) and (int(source.data_ptr()) % 16) != 0:
        raise ValueError("owned-row allgather requires 16-byte aligned CUDA source pointer")
    if out.is_cuda and _is_concrete_tensor(out) and (int(out.data_ptr()) % 16) != 0:
        raise ValueError("owned-row allgather requires 16-byte aligned CUDA output pointer")
    operation = _AG_OWNERS[handle]
    plan = operation.plan if getattr(operation, "_uses_owner_plan", False) else None
    _run_owned_row_allgather(operation.runtime, source, out=out, plan=plan)


@_owned_row_allgather_op.register_fake
def _fake_owned_row_allgather(source, out, dependencies, handle):
    pass


@torch.library.custom_op("flare::candidate_owner_stage", mutates_args=("indices", "scores"))
def _stage(local_indices: torch.Tensor, local_scores: torch.Tensor,
           indices: torch.Tensor, scores: torch.Tensor, dependencies: list[torch.Tensor], handle: int) -> None:
    operation = _OWNERS[handle]
    if (indices.data_ptr() != operation.indices.data_ptr()
            or scores.data_ptr() != operation.scores.data_ptr()):
        raise ValueError("candidate-stage outputs must alias the reserved channel views")
    with operation.runtime.capture(plan=operation.plan):
        operation.runtime.stage_candidates(local_indices, local_scores, plan=operation.plan)


@_stage.register_fake
def _fake_stage(local_indices, local_scores, indices, scores, dependencies, handle):
    pass


@torch.library.custom_op("flare::candidate_owner_stage_counted", mutates_args=("indices", "scores", "counts"))
def _stage_counted(local_indices: torch.Tensor, local_scores: torch.Tensor, local_counts: torch.Tensor,
                   indices: torch.Tensor, scores: torch.Tensor, counts: torch.Tensor,
                   dependencies: list[torch.Tensor], handle: int) -> None:
    operation = _OWNERS[handle]
    if (indices.data_ptr() != operation.indices.data_ptr()
            or scores.data_ptr() != operation.scores.data_ptr()
            or counts.data_ptr() != operation.counts.data_ptr()):
        raise ValueError("counted candidate-stage outputs must alias the reserved channel views")
    with operation.runtime.capture(plan=operation.plan):
        operation.runtime.stage_candidates(local_indices, local_scores, local_counts, plan=operation.plan)


@_stage_counted.register_fake
def _fake_stage_counted(local_indices, local_scores, local_counts, indices, scores, counts, dependencies, handle):
    pass


class PreparedCandidateOwnerStage:
    """Deliver rank-major score/ID rows to their contiguous row partitions.

    Every rank declares and executes the same call. Outputs alias fixed channel
    storage; their consumers must complete before another call reuses it.
    """

    def __init__(self, local_indices, local_scores, *, runtime, session, coordinator, name,
                 local_counts=None, dependencies=()):
        self.runtime = runtime
        self.local_indices, self.local_scores, self.local_counts = local_indices, local_scores, local_counts
        self.dependencies = list(dependencies)
        self.indices, self.scores = runtime.graph_candidate_views(local_indices.shape[0])
        self.counts = None if local_counts is None else runtime.graph_count_views(local_indices.shape[0])
        call = dict(local_indices=local_indices, local_scores=local_scores, local_counts=local_counts)
        self.plan = pcie.owner_plan(
            pcie.owner_query_from_runtime(runtime, call=call), runtime=runtime)
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: pcie.owner_prepared_call(state, **call),
            collective=pcie.owner_collective(runtime, key=name)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.local_indices = self.local_scores = self.local_counts = None
        self.dependencies = []

    def __call__(self, local_indices=None, local_scores=None, local_counts=None, *, dependencies=()):
        local_indices = self.local_indices if local_indices is None else local_indices
        local_scores = self.local_scores if local_scores is None else local_scores
        if self.counts is not None:
            local_counts = self.local_counts if local_counts is None else local_counts
            _stage_counted(local_indices, local_scores, local_counts,
                           self.indices, self.scores, self.counts,
                           [*self.dependencies, *dependencies], self.handle)
            return self.indices, self.scores, self.counts
        _stage(local_indices, local_scores, self.indices, self.scores,
               [*self.dependencies, *dependencies], self.handle)
        return self.indices, self.scores


@triton.jit
def _encode_owned_rows(Source, Rank, Send, ROWS: tl.constexpr, OWNER_ROWS: tl.constexpr,
                       ROW_BYTES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    local_row = row - tl.load(Rank) * OWNER_ROWS
    value = tl.full((BLOCK,), 0, tl.uint8)
    if (local_row >= 0) & (local_row < OWNER_ROWS):
        value = tl.load(Source + local_row * ROW_BYTES + column, column < ROW_BYTES, other=0)
    tl.store(Send + row * ROW_BYTES + column, value.to(tl.float32), column < ROW_BYTES)


@triton.jit
def _decode_owned_rows(Received, Output, ROW_BYTES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Received + row * ROW_BYTES + column, column < ROW_BYTES, other=0)
    tl.store(Output + row * ROW_BYTES + column, value.to(tl.uint8), column < ROW_BYTES)


class PreparedOwnedRowBroadcast:
    """Copy contiguous row partitions to every rank without changing payload bits.

    Source rows belong to the channel rank: rank r supplies rows starting at
    r*ceil(total_rows/world). The supplied int64 rank tensor must identify that
    rank on the device. Each byte is represented as a BF16 integer in [0,255];
    all other ranks contribute zero. Reduction is therefore exact, including
    payloads that represent negative integers, signed zero or NaNs.
    """

    def __init__(self, source, output, rank, *, runtime, session, coordinator, name, buffers=None):
        world = 1 if runtime is None else runtime.world_size
        if (source.ndim != 2 or output.ndim != 2 or min(output.shape) <= 0
                or source.shape != (-(-output.shape[0] // world), output.shape[1])
                or source.dtype != output.dtype or source.device != output.device
                or not source.is_contiguous() or not output.is_contiguous()
                or rank.shape != (1,) or rank.dtype != torch.int64 or rank.device != source.device):
            raise ValueError("owned-row broadcast requires contiguous matching row partitions and an int64 group rank")
        self.source, self.output, self.rank = source, output, rank
        self.rows, self.owner_rows = output.shape[0], source.shape[0]
        self.row_bytes = output.shape[1] * output.element_size()
        if self.row_bytes % 16:
            raise ValueError("owned-row payload bytes must be a multiple of 16")
        def allocate():
            shape = (self.rows, self.row_bytes)
            return (torch.empty(shape, dtype=torch.bfloat16, device=source.device) if buffers is None
                    else buffers.zeros(shape, torch.bfloat16))
        self.send, self.received = allocate(), allocate()
        self.reduction = PreparedAllReduce(self.send, self.received, runtime=runtime,
            session=session, coordinator=coordinator, name=name)

    def functional(self, *, session):
        self.output_layout = tuple(self.output.shape), self.output.dtype
        self.source = self.output = self.send = self.received = None
        self.reduction.functional(session=session)
        return self

    def reduce_and_decode(self, send, output=None):
        """All-reduce pre-encoded BF16 byte rows in ``send`` and decode bit-exact into ``output``."""
        if output is None:
            if self.output is not None:
                output = self.output
            else:
                shape, dtype = self.output_layout
                output = torch.empty(shape, dtype=dtype, device=send.device)
        received = self.reduction(send)
        if received.is_cuda:
            grid = (self.rows, triton.cdiv(self.row_bytes, 1024))
            torch.library.wrap_triton(_decode_owned_rows)[grid](
                received, output.view(torch.uint8), ROW_BYTES=self.row_bytes, BLOCK=1024, num_warps=4)
        else:
            output.view(torch.uint8).reshape(self.rows, self.row_bytes).copy_(received.to(torch.uint8))
        return output

    def __call__(self, source=None, *, output=None):
        if source is None:
            source, send = self.source, self.send
            out_dst = self.output if output is None else output
        else:
            shape, dtype = self.output_layout
            out_dst = torch.empty(shape, dtype=dtype, device=source.device) if output is None else output
            send = torch.empty((self.rows, self.row_bytes), dtype=torch.bfloat16, device=source.device)
        grid = (self.rows, triton.cdiv(self.row_bytes, 1024))
        torch.library.wrap_triton(_encode_owned_rows)[grid](
            source.view(torch.uint8), self.rank, send,
            ROWS=self.rows, OWNER_ROWS=self.owner_rows, ROW_BYTES=self.row_bytes, BLOCK=1024, num_warps=4)
        return self.reduce_and_decode(send, output=out_dst)


class PreparedOwnedRowAllGather:
    """Replicate contiguous owned row partitions raw via ``SmP2PAllGather``.

    Rank ``r`` supplies its owned slice ``[owner_rows, cols]`` (for global rows
    ``[r * owner_rows : min(rows, (r + 1) * owner_rows)]``) directly in raw payload
    bytes (e.g. ``int32``, 4 B/elem, zero BF16 encoding/decoding and zero all-reduce
    zero-padding bloat). When ``rows % world == 0`` and caller passes a contiguous
    16-byte-aligned ``output``, writes directly into ``output.view(world, owner_rows, cols)``
    with zero copy.
    """

    @staticmethod
    def fits(source, runtime, *, output=None) -> bool:
        """Return True when ``runtime`` can carry ``source`` (and optional ``output``) raw."""
        error, _ = _owned_row_allgather_tensors_error(source, runtime, output=output)
        return error is None

    def __init__(self, source, output, *, runtime, session, coordinator, name, buffers):
        error, shard_cap = _owned_row_allgather_tensors_error(source, runtime, output=output)
        if error is not None:
            raise ValueError(error)
        assert shard_cap is not None
        if buffers is None:
            raise ValueError("owned-row allgather requires a SharedBuffers-compatible buffer allocator")
        world = int(runtime.world_size)
        self.runtime = runtime
        self.source, self.output = source, output
        self._device = source.device
        self.world = world
        self.rows, self.cols = int(output.shape[0]), int(output.shape[1])
        self.owner_rows = int(source.shape[0])
        self.output_layout = (tuple(output.shape), output.dtype)
        # Pre-allocate staging via a dedicated 2D SharedBuffers key (so shape[1:] == (cols,) stays
        # invariant across capacities and never collides with PreparedOwnedRowBroadcast ordinals)
        # when rows % world != 0; functional() defers releasing it to session finalization.
        if self.rows != self.world * self.owner_rows:
            staging_shape = (self.world, self.owner_rows, self.cols)
            staging_2d = (
                buffers.buffer(
                    "owned_row_allgather.staging",
                    (self.world * self.owner_rows, self.cols),
                    output.dtype,
                )
                if callable(getattr(buffers, "buffer", None))
                else buffers.zeros((self.world * self.owner_rows, self.cols), output.dtype)
            )
            self._gather_staging = staging_2d.view(*staging_shape)
        else:
            self._gather_staging = None
        staging = self._gather_staging
        is_sm_p2p = _sm_p2p_all_gather(runtime)
        collective = _owned_row_allgather_collective(
            runtime,
            key=name,
            device=source.device,
            require_group=coordinator is not None or is_sm_p2p,
        )
        self._uses_owner_plan = is_sm_p2p
        if is_sm_p2p:
            staged_example = (
                staging
                if staging is not None
                else output.view(self.world, self.owner_rows, self.cols)
            )
            query = pcie.owner_query_from_runtime(
                runtime,
                surface="SmP2PAllGather.all_gather_to_dst",
                call={"inp": source, "out": staged_example},
            )
            self.plan = pcie.owner_plan(query, runtime=runtime)

            def prepare_call(state):
                call = pcie.owner_prepared_call(state, inp=source, out=staged_example)
                return PreparedCall(
                    run=call.run,
                    output=output,
                    capture_safe=call.capture_safe,
                    capture_context=call.capture_context,
                    owners=(*call.owners, output),
                )
        else:
            self.plan = _owned_row_allgather_plan(
                runtime,
                rows=self.rows,
                owner_rows=self.owner_rows,
                cols=self.cols,
                dtype=output.dtype,
                shard_capacity=shard_cap,
                device=source.device,
            )

            def prepare_call(state):
                staged = (
                    staging
                    if staging is not None
                    else output.view(self.world, self.owner_rows, self.cols)
                )
                rt = getattr(state, "runtime", state)
                return PreparedCall(
                    run=lambda: _run_owned_row_allgather(rt, source, out=staged),
                    output=output,
                    capture_safe=True,
                    owners=(state, rt, source, output, staged),
                )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=prepare_call,
                    collective=collective,
                ),
            ),
            coordinator=coordinator,
        )
        self.handle = next(_AG_HANDLES)
        _AG_OWNERS[self.handle] = self

    def functional(self, *, session):
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.source = self.output = self._gather_staging = None

    def __call__(self, source=None, *, output=None, dependencies=()):
        """Execute owned-row all-gather.

        When ``rows == world * owner_rows`` and ``target`` is contiguous and 16-byte aligned, the
        all-gather writes directly into ``target``. When ``rows % world != 0``, eager mode reuses
        the pre-allocated ``_gather_staging`` buffer for CUDA-graph capture safety while functional
        mode allocates an intermediate staging tensor for whole-forward graph lowering.
        """
        src = self.source if source is None else source
        if src is None:
            raise ValueError("functional owned-row allgather requires an explicit source tensor")
        exp_dtype = self.output_layout[1]
        if (
            tuple(src.shape) != (self.owner_rows, self.cols)
            or src.dtype != exp_dtype
            or src.device != self._device
        ):
            raise ValueError(
                f"owned-row allgather source must have shape {(self.owner_rows, self.cols)}, "
                f"dtype {exp_dtype}, and device {self._device}, "
                f"got {tuple(src.shape)} {src.dtype} on {src.device}"
            )
        owned = src.contiguous()
        target = self.output if output is None else output
        if target is not None:
            if (
                target.device != owned.device
                or tuple(target.shape) != (self.rows, self.cols)
                or target.dtype != owned.dtype
            ):
                raise ValueError(
                    f"owned-row allgather output must have shape {(self.rows, self.cols)}, "
                    f"dtype {owned.dtype}, and device {owned.device}"
                )
        direct_aligned = True
        if target is not None and target.is_cuda and _is_concrete_tensor(target):
            direct_aligned = (int(target.data_ptr()) % 16) == 0
        if (
            target is not None
            and direct_aligned
            and self.rows == self.world * self.owner_rows
            and target.is_contiguous()
        ):
            gathered = target.view(self.world, self.owner_rows, self.cols)
            _owned_row_allgather_op(owned, gathered, [*dependencies, owned], self.handle)
            return target
        if (
            self._gather_staging is not None
            and self._gather_staging.device == owned.device
            and self._gather_staging.dtype == owned.dtype
        ):
            gathered = self._gather_staging
        else:
            if (
                self.output is not None
                and owned.is_cuda
                and _is_concrete_tensor(owned)
                and torch.cuda.is_current_stream_capturing()
            ):
                raise ValueError(
                    "owned-row allgather requires contiguous 16-byte-aligned output during eager "
                    "CUDA graph capture when staging is not pre-allocated"
                )
            gathered = torch.empty(
                (self.world, self.owner_rows, self.cols),
                dtype=owned.dtype,
                device=owned.device,
            )
        _owned_row_allgather_op(owned, gathered, [*dependencies, owned], self.handle)
        result = gathered.view(self.world * self.owner_rows, self.cols)[: self.rows]
        if target is not None:
            target.copy_(result)
            return target
        return result


class PreparedGatheredRows:
    """Gather complete packets of owned rows and restore contiguous rank order."""

    @staticmethod
    def fits(source, runtime):
        if runtime is None:
            return False
        packet_bytes = runtime.heads_per_rank * runtime.query_head_dim * torch.bfloat16.itemsize
        row_bytes = source.shape[1] * source.element_size()
        return (packet_bytes % row_bytes == 0 and source.nbytes % packet_bytes == 0
                and 0 < source.nbytes // packet_bytes <= runtime.max_batch_size)

    def __init__(self, source, output, *, runtime, session, coordinator, name, buffers):
        from hyperflare_ampere_ada_recipes.components.collectives import PreparedAllGather

        self.source, self.output = source, output
        self.rows, self.columns = output.shape
        self.world, self.owned = runtime.world_size, source.shape[0]
        self.packet_width = runtime.heads_per_rank * runtime.query_head_dim
        if not self.fits(source, runtime) or self.owned != -(-self.rows // self.world):
            raise ValueError("owned rows must occupy whole gather packets and cover the output")
        self.packets = source.nbytes // (self.packet_width * torch.bfloat16.itemsize)
        self.gather = PreparedAllGather(source.view(torch.bfloat16).view(self.packets, self.packet_width),
            buffers.zeros((self.packets, self.packet_width * self.world), torch.bfloat16), runtime=runtime,
            session=session, coordinator=coordinator, name=name)

    def functional(self, *, session):
        self.gather.functional(session=session)
        self.source = self.output = None
        return self

    def __call__(self, source=None):
        owned = self.source if source is None else source
        packets = self.gather(owned.view(torch.bfloat16).view(self.packets, self.packet_width))
        by_rank = packets.view(owned.dtype).reshape(self.packets, self.world, -1, self.columns)
        result = by_rank.transpose(0, 1).reshape(self.world * self.owned, self.columns)[:self.rows]
        if source is None:
            self.output.copy_(result)
            return self.output
        return result
