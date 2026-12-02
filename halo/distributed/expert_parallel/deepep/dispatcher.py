"""The DeepEP token dispatcher, its dispatch/combine autograd functions and their checkpoint-recompute replay."""

from __future__ import annotations

import contextlib
import logging
import sys
import weakref
from typing import NamedTuple

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.backends import (
    DeepEPBackend,
    build_ep_backend,
    deep_ep,
    deep_ep_available,
    free_all_ep_buffers,
)
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.env import env_flag, env_non_negative_int
from halo.models.gradient_checkpointing import active_recompute_scope, current_graph_task, in_backward_pass
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Dispatchers holding a claim, which teardown drops. Weak, so it follows each rank's garbage collector and never
# decides which buffers are freed or in what order.
_live_dispatchers: weakref.WeakValueDictionary = weakref.WeakValueDictionary()

_combine_prefetch_streams: dict[int, torch.cuda.Stream] = {}
_prefetch_callback_graph_id: dict[int, int] = {}
_COMBINE_PREFETCH_COUNTERS: dict[str, int] = {"launched": 0, "consumed": 0, "fallback": 0}


def combine_prefetch_enabled() -> bool:
    """Read per call so tests and A/B runs can toggle ``HALO_EP_COMBINE_PREFETCH`` without reinstalling."""
    return env_flag("HALO_EP_COMBINE_PREFETCH", True)


def combine_prefetch_min_tokens() -> int:
    """Minimum token count for async Pass-2 ``combine_backward`` prefetch."""
    return env_non_negative_int("HALO_EP_COMBINE_PREFETCH_MIN_TOKENS", 2048)


def _get_combine_prefetch_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _combine_prefetch_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _combine_prefetch_streams[idx] = stream
    return stream


def wait_combine_prefetch_stream() -> None:
    """Synchronize the current stream with any active ``combine_backward`` prefetch stream on this device."""
    if not _combine_prefetch_streams or not torch.cuda.is_available():
        return
    idx = torch.cuda.current_device()
    comm = _combine_prefetch_streams.get(idx)
    if comm is not None:
        torch.cuda.current_stream(idx).wait_stream(comm)


class PrefetchedCombineBwd(NamedTuple):
    dispatcher: DeepEPDispatcher
    handle: object
    grad_x: torch.Tensor
    done_event: torch.cuda.Event | None
    src_ptr: int
    src_ver: int
    src_numel: int
    src_dtype: torch.dtype


def drain_prefetched_combine_bwd(prefetched: PrefetchedCombineBwd) -> None:
    """Ensure the prefetch stream finished using the shared DeepEP arena and hand tensor lifetime to current stream."""
    if prefetched.done_event is not None:
        cur = torch.cuda.current_stream(prefetched.grad_x.device)
        cur.wait_event(prefetched.done_event)
        prefetched.grad_x.record_stream(cur)


def launch_combine_backward_prefetch(
    dispatcher: DeepEPDispatcher,
    handle: object,
    grad_output: torch.Tensor,
    expected_shape: tuple[int, ...],
    expected_dtype: torch.dtype,
) -> tuple[PrefetchedCombineBwd | None, object, torch.Tensor | None]:
    """Launch ``combine_backward`` ahead of Pass-2 recompute on a dedicated comm stream so NVLink dispatch overlaps
    with Pass-2 MoE compute without Pass-2 rank-imbalance barrier skew. Never enqueues post-dispatch kernels on the
    comm stream (preserves ``CUDA_DEVICE_MAX_CONNECTIONS=1`` FIFO concurrency)."""
    if tuple(grad_output.shape) != expected_shape or grad_output.dtype != expected_dtype:
        return None, None, None
    replacement: torch.Tensor | None = None
    if grad_output.is_contiguous():
        grad_c = grad_output
    else:
        grad_c = grad_output.contiguous()
        replacement = grad_c
    grad_2d = grad_c.view(-1, grad_c.shape[-1])
    done_event: torch.cuda.Event | None = None
    if grad_2d.is_cuda:
        dev = grad_2d.device
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        cur = torch.cuda.current_stream(dev)
        comm = _get_combine_prefetch_stream(dev)
        comm.wait_stream(cur)
        grad_2d.record_stream(comm)
        with torch.cuda.stream(comm):
            grad_x = dispatcher.backend.combine_backward(grad_2d, handle)
            done_event = torch.cuda.Event()
            done_event.record(comm)
        graph_id = current_graph_task()
        if graph_id != -1 and _prefetch_callback_graph_id.get(idx) != graph_id:
            _prefetch_callback_graph_id[idx] = graph_id
            torch.autograd.Variable._execution_engine.queue_callback(wait_combine_prefetch_stream)
    else:
        grad_x = dispatcher.backend.combine_backward(grad_2d, handle)
    _COMBINE_PREFETCH_COUNTERS["launched"] += 1
    prefetched = PrefetchedCombineBwd(
        dispatcher=dispatcher,
        handle=handle,
        grad_x=grad_x,
        done_event=done_event,
        src_ptr=grad_2d.data_ptr(),
        src_ver=grad_2d._version,
        src_numel=grad_2d.numel(),
        src_dtype=grad_2d.dtype,
    )
    return prefetched, drain_prefetched_combine_bwd, replacement


def _deterministic_dispatch() -> bool:
    """HF's ``Trainer.__init__`` turns torch's deterministic mode on for ``full_determinism``."""
    return torch.are_deterministic_algorithms_enabled()


def _release_uninitialized_memory_fill() -> None:
    """Switch off ``fill_uninitialized_memory`` under deterministic mode, for the process: DeepEP asserts the two are
    not on together (the fill races its communication-stream allocations)."""
    if torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory:
        torch.utils.deterministic.fill_uninitialized_memory = False
        if is_global_main_process():
            logger.warning(
                "Deterministic algorithms are on with an EP model: setting "
                "torch.utils.deterministic.fill_uninitialized_memory=False for the rest of the process, "
                "which DeepEP's dispatch and combine require under deterministic mode."
            )


def _prepare_wire_tensor(tensor: torch.Tensor, dispatcher: DeepEPDispatcher) -> torch.Tensor:
    """Keep a pre-padded ``[:, :hidden]`` view strided at ``wire_padded_hidden`` intact so ``_ElasticBackend._pad`` can
    re-view it in place without copying; materialize contiguity for every other input."""
    padded = getattr(dispatcher, "wire_padded_hidden", None)
    if padded is not None and tensor.is_cuda and tensor.ndim == 2 and tensor.stride() == (padded, 1):
        return tensor
    return tensor.contiguous()


def _dispatch_backward(ctx, grad_recv_x: torch.Tensor, grad_recv_topk_weights) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradient of a dispatch: a combine over the layout cached on ``ctx.handle``."""
    grad_x, grad_topk_weights = ctx.dispatcher.backend.dispatch_backward(
        _prepare_wire_tensor(grad_recv_x, ctx.dispatcher), grad_recv_topk_weights, ctx.handle
    )
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x, grad_topk_weights


def _combine_backward(ctx, grad_combined_x: torch.Tensor) -> torch.Tensor:
    """The gradient of a combine: a dispatch over the layout cached on ``ctx.handle``."""
    grad_x = ctx.dispatcher.backend.combine_backward(grad_combined_x.contiguous(), ctx.handle)
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x


class DeepEPDispatchFunction(torch.autograd.Function):
    """DeepEP dispatch; its backward is a combine. The handle and receive counts pass through as non-tensor outputs."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, dispatcher):
        x = x.contiguous()
        topk_idx = topk_idx.contiguous().to(deep_ep().topk_idx_t)
        # DeepEP asserts contiguous float32 top-k weights.
        topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.backend.dispatch_forward(
            x, topk_idx, topk_weights
        )
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle, grad_recv_counts):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        return grad_x, None, grad_topk_weights, None


class DeepEPCombineFunction(torch.autograd.Function):
    """DeepEP combine; its backward is a dispatch reusing the layout ``handle`` carries."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, topk_weights: torch.Tensor, handle: object, dispatcher):
        x = _prepare_wire_tensor(x, dispatcher)
        topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
        combined_x = dispatcher.backend.combine_forward(x, topk_weights, handle)
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        return combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        return _combine_backward(ctx, grad_combined_x), None, None, None


class ReplayDispatchFunction(torch.autograd.Function):
    """A dispatch replayed from its cached results during the GC recompute; its backward is the combine."""

    @staticmethod
    def forward(
        ctx,
        x,
        topk_idx,
        topk_weights,
        dispatcher,
        cached_recv_x,
        cached_recv_topk_idx,
        cached_recv_topk_weights,
        cached_handle,
    ):
        ctx.dispatcher = dispatcher
        ctx.handle = cached_handle
        ctx.input_dtype = x.dtype
        return cached_recv_x, cached_recv_topk_idx, cached_recv_topk_weights, cached_handle

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        return grad_x, None, grad_topk_weights, None, None, None, None, None


class ReplayCombineFunction(torch.autograd.Function):
    """A combine replayed from its cached result during the GC recompute; its backward is the dispatch."""

    @staticmethod
    def forward(ctx, x, topk_weights, handle, dispatcher, cached_combined_x, prefetched=None):
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.prefetched = prefetched
        return cached_combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        prefetched = ctx.prefetched
        ctx.prefetched = None
        if prefetched is not None and prefetched.dispatcher is ctx.dispatcher and prefetched.handle is ctx.handle:
            # Always wait before any fallback dispatch so the shared DeepEP arena is guaranteed idle.
            drain_prefetched_combine_bwd(prefetched)
            if (
                grad_combined_x.is_contiguous()
                and grad_combined_x.data_ptr() == prefetched.src_ptr
                and grad_combined_x._version == prefetched.src_ver
                and grad_combined_x.numel() == prefetched.src_numel
                and grad_combined_x.dtype == prefetched.src_dtype
            ):
                _COMBINE_PREFETCH_COUNTERS["consumed"] += 1
                grad_x = prefetched.grad_x
                if grad_x.dtype != ctx.input_dtype:
                    grad_x = grad_x.to(ctx.input_dtype)
                return grad_x, None, None, None, None, None
            _COMBINE_PREFETCH_COUNTERS["fallback"] += 1
        return _combine_backward(ctx, grad_combined_x), None, None, None, None, None


class DeepEPDispatcher:
    """One MoE layer's token dispatcher. At ``ep_size <= 1`` every expert is local (and DeepEP cannot run), so dispatch
    and combine are the identity and no backend is built."""

    def __init__(self, ep_config: EPConfig, num_experts: int, hidden_dim: int):
        self.ep_config = ep_config
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        # Under expert TP each ETP group dispatches within its own sub-EP group; without it this is the EP group.
        self.dispatch_group = ep_config.dispatch_ep_group
        self.ep_size = ep_config.ep_size
        self.spans_domains = ep_config.spans_domains
        self._noop = self.ep_size <= 1
        self._live = False
        self.backend: DeepEPBackend | None = None

        if self._noop:
            if is_global_main_process():
                logger.info(f"DeepEPDispatcher (noop): all experts local, ep_size={self.ep_size}")
            return
        if not deep_ep_available():
            raise ImportError(
                "DeepEP is required for Expert Parallelism but is not installed. "
                "See agent-docs/infrastructure/deepep.md for installation instructions."
            )
        self.backend = build_ep_backend(self, ep_config.ep_buffer_backend)

    @property
    def wire_padded_hidden(self) -> int | None:
        return self.backend.wire_padded_hidden if self.backend is not None else None

    def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, *, owner: nn.Module):
        """Dispatch tokens to their experts' ranks →
        ``(recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts)``; the identity in no-op mode. In a recompute
        scope the original pass caches its results under ``owner`` and the recompute replays them, since a second
        DeepEP dispatch invalidates the original backward's handle and corrupts every gradient."""
        if self._noop:
            return x, topk_idx, topk_weights, None, None
        scope = active_recompute_scope()
        if scope is None and owner.training and in_backward_pass():
            raise RuntimeError(
                f"{type(owner).__name__}: training forward inside backward with no EP checkpoint "
                f"scope — gradient checkpointing was re-enabled without install_recompute_scopes "
                f"(TRL's disable_gradient_checkpointing context manager re-installs a bare "
                f"checkpoint on exit). A second DeepEP dispatch here corrupts every gradient."
            )
        slot = scope.slot(owner, "dispatch") if scope is not None else None
        if scope is not None and scope.is_recompute:
            replayed = ReplayDispatchFunction.apply(
                x,
                topk_idx,
                topk_weights,
                self,
                slot["recv_x"],
                slot["recv_topk_idx"],
                slot["recv_topk_weights"],
                slot["handle"],
            )
            return (*replayed, slot["recv_counts"])
        self._ensure_buffer(x.shape[0], topk_idx.shape[1])
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = DeepEPDispatchFunction.apply(
            x, topk_idx, topk_weights, self
        )
        if slot is not None:
            # Detached aliases, not clones: DeepEP's copy epilogue lands every result in an allocator-owned
            # tensor (never a view of the shared arena) and nothing downstream writes into them in place.
            slot.update(
                recv_x=recv_x.detach(),
                recv_topk_idx=recv_topk_idx.detach() if recv_topk_idx is not None else None,
                recv_topk_weights=recv_topk_weights.detach() if recv_topk_weights is not None else None,
                handle=handle,
                recv_counts=recv_counts,
            )
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    def _ensure_buffer(self, num_tokens: int, num_topk: int) -> None:
        """COLLECTIVE over the EP group."""
        _release_uninitialized_memory_fill()
        self.backend.ensure(num_tokens, num_topk, deterministic=_deterministic_dispatch())
        if not self._live:
            _live_dispatchers[id(self)] = self
            self._live = True

    def combine(
        self, x: torch.Tensor, topk_weights: torch.Tensor, handle: object, *, owner: nn.Module
    ) -> torch.Tensor:
        """Combine expert outputs back to their tokens' positions; the identity in no-op mode. Replayed under
        ``owner`` in a recompute like :meth:`dispatch`, since the combine writes the same shared buffer."""
        if self._noop:
            return x
        scope = active_recompute_scope()
        if scope is None:
            return DeepEPCombineFunction.apply(x, topk_weights, handle, self)
        slot = scope.slot(owner, "combine")
        if scope.is_recompute:
            prefetched = scope.consume_prefetched_combine_bwd()
            return ReplayCombineFunction.apply(x, topk_weights, handle, self, slot["combined"], prefetched)
        combined = DeepEPCombineFunction.apply(x, topk_weights, handle, self)
        slot["combined"] = combined.detach()
        scope.record_combine_for_prefetch(self, handle)
        return combined

    def destroy(self, *, free_buffer: bool = True) -> None:
        """Drop this layer's claim (idempotent). With ``free_buffer``, COLLECTIVE over the EP group: freed once no
        layer on any rank claims it, so call only from a rank-synchronized point."""
        if not self._live:
            return
        self._live = False  # first, against re-entry
        _live_dispatchers.pop(id(self), None)
        self.backend.destroy(free_buffer=free_buffer)

    def __del__(self, _is_finalizing=sys.is_finalizing):
        # Interpreter teardown can clear this module's globals before the finalizer runs, so the
        # shutdown probe is bound as a default; past it the CUDA context may already be gone.
        if _is_finalizing():
            return
        # Drop the claim only: freeing is a collective, and the garbage collector fires at a moment no
        # other rank agrees on. destroy_all_dispatchers() frees what this leaves, at a barriered teardown.
        with contextlib.suppress(Exception):
            self.destroy(free_buffer=False)


def destroy_all_dispatchers() -> None:
    """COLLECTIVE over the world. Free every DeepEP buffer; call before ``dist.destroy_process_group()``, as Gin frees
    through the group communicator (after it, ``cudaErrorIllegalAddress``). The leading barrier aligns ranks after
    rank-asymmetric work under the process-group timeout, instead of the device-side
    ``HALO_DEEPEP_GPU_TIMEOUT_SECONDS`` spin of ``buffer.destroy()``; a MoE-less pipeline stage enters it too.
    Dispatchers only drop claims and arenas free in build order, since live dispatchers depend on each rank's GC and a
    free on the last claim would spin ranks in different barriers."""
    wait_combine_prefetch_stream()
    barrier()
    for dispatcher in list(_live_dispatchers.values()):
        dispatcher.destroy(free_buffer=False)
    free_all_ep_buffers()
    # The capacity entries hold their EP groups, which would pin every communicator past teardown.
    capacity_scope.clear()
