"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount
from halo.kernels.triton_launch import cuda_device_index, fast_call

_BLOCK_H = 1024
_PAD_FAST_CACHE: dict[tuple, list] = {}
_GATHER_FAST_CACHE: dict[tuple, list] = {}
_UNPERM_BWD_FAST_CACHE: dict[tuple, list] = {}
_PAD_KWARGS = {"BLOCK_H": _BLOCK_H}
_UNPERM_BWD_KWARGS = {"BLOCK_H": _BLOCK_H}
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16
# Per-device one-shot tag ``(data_ptr, n_rows, padded_hidden)`` for buffers whose tail [hidden:padded_hidden]
# was zero-filled directly inside ``_gather_reduce_kernel`` (holds only integers, zero tensor references).
_last_zero_padded: dict[int, tuple[int, int, int]] = {}


def _record_zero_padded(buf: torch.Tensor, padded_hidden: int) -> None:
    dev = buf.device.index if buf.device.index is not None else -1
    _last_zero_padded[dev] = (buf.data_ptr(), buf.shape[0], padded_hidden)


def consume_verified_zero_padded(tensor: torch.Tensor, padded_hidden: int) -> bool:
    """True (and consumes the one-shot tag) when ``tensor`` is an unmutated ``[:, :hidden]`` view over the latest
    zero-padded ``_gather_reduce`` allocation on its device, safe to re-view via ``torch.as_strided``."""
    if not tensor.is_cuda or tensor.ndim != 2 or tensor.shape[0] == 0:
        return False
    if tensor.stride() != (padded_hidden, 1) or tensor.storage_offset() != 0 or tensor._version != 0:
        return False
    dev = tensor.device.index if tensor.device.index is not None else -1
    tag = _last_zero_padded.get(dev)
    if tag != (tensor.data_ptr(), tensor.shape[0], padded_hidden):
        return False
    if tensor.untyped_storage().nbytes() < tensor.shape[0] * padded_hidden * tensor.element_size():
        return False
    _last_zero_padded.pop(dev, None)
    return True


# ``n_src`` (the dispatch's sorted-row count) varies across calls; keep ``out_stride`` specialized so 16-aligned
# hidden/wire widths (e.g. 2688 and 2816) share one 128-bit vectorized binary.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    out_stride,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1) * BLOCK_H
    cols = col_start + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    out_mask = cols < out_stride
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if col_start < hidden:
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_map_ptr + row * TOP_K + k)
            # src_row is CTA-uniform; skipping sentinel slots avoids ~78% wasted loads under EP=8 with zero divergence.
            if src_row < n_src:
                vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
                if HAS_WEIGHT:
                    vals = vals * tl.load(weight_ptr + src_row).to(tl.float32)
                acc += vals
    tl.store(out_ptr + row * out_stride + cols, acc, mask=out_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _pad_rows_kernel(
    src_ptr,
    out_ptr,
    n_rows,
    src_stride,
    hidden,
    padded_hidden,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    vals = tl.load(src_ptr + row * src_stride + cols, mask=cols < hidden, other=0.0)
    tl.store(out_ptr + row * padded_hidden + cols, vals, mask=cols < padded_hidden)


def pad_rows_zero(tensor: torch.Tensor, padded_hidden: int) -> torch.Tensor:
    """Zero-pad the last dimension of ``tensor`` to ``padded_hidden`` in one coalesced Triton kernel on CUDA."""
    hidden = tensor.shape[-1]
    if padded_hidden <= hidden:
        return tensor
    out = tensor.new_empty((*tensor.shape[:-1], padded_hidden))
    n_rows = out.numel() // padded_hidden
    if n_rows == 0:
        return out
    if not tensor.is_cuda:
        out[..., :hidden].copy_(tensor)
        out[..., hidden:].zero_()
        return out
    src = tensor if tensor.stride(-1) == 1 else tensor.contiguous()
    try:
        src2d = src.view(n_rows, hidden)
    except RuntimeError:
        src2d = src.contiguous().view(n_rows, hidden)
    out2d = out.view(n_rows, padded_hidden)
    dev_idx = cuda_device_index(src2d.device)
    src_s0 = src2d.stride(0)
    slots = None
    if (src2d.data_ptr() & 15) == 0:
        key = (dev_idx, src2d.dtype, (src_s0 & 15) == 0, src_s0 == 1, hidden, padded_hidden)
        slots = _PAD_FAST_CACHE.get(key)
        if slots is None:
            slots = [None]
            _PAD_FAST_CACHE[key] = slots
    fast_call(
        _pad_rows_kernel,
        slots,
        0,
        dev_idx,
        (n_rows, triton.cdiv(padded_hidden, _BLOCK_H), 1),
        (src2d, out2d, n_rows, src_s0, hidden, padded_hidden),
        _PAD_KWARGS,
    )
    return out


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(
    src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None, *, pad_to: int | None = None
) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight.
    When ``pad_to > hidden``, writes zero-padded rows of width ``pad_to``, records the one-shot verification tag, and
    returns the ``[:, :hidden]`` view."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out_stride = pad_to if (pad_to is not None and pad_to > hidden) else hidden
    buf = torch.empty((n_out, out_stride), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return buf[:, :hidden] if out_stride > hidden else buf
    src = src.contiguous()
    w_arg = weight.contiguous() if weight is not None else src
    inv_c = inv_map.contiguous()
    dev_idx = cuda_device_index(src.device)
    slots = None
    if (src.data_ptr() & 15) == 0 and (w_arg.data_ptr() & 15) == 0 and (inv_c.data_ptr() & 15) == 0:
        key = (
            dev_idx,
            src.dtype,
            weight.dtype if weight is not None else None,
            inv_c.dtype,
            hidden,
            out_stride,
            top_k,
        )
        slots = _GATHER_FAST_CACHE.get(key)
        if slots is None:
            slots = [None]
            _GATHER_FAST_CACHE[key] = slots
    fast_call(
        _gather_reduce_kernel,
        slots,
        0,
        dev_idx,
        (n_out, triton.cdiv(out_stride, _BLOCK_H), 1),
        (src, w_arg, inv_c, buf, src.shape[0], hidden, out_stride),
        {"TOP_K": top_k, "HAS_WEIGHT": weight is not None, "BLOCK_H": _BLOCK_H},
    )
    if out_stride > hidden:
        _record_zero_padded(buf, out_stride)
        return buf[:, :hidden]
    return buf


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(
    src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None, *, pad_to: int | None = None
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight, pad_to=pad_to)
    return padded_gather_reduce(src, inv_map, weight)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    _supports_pad_to = True

    @staticmethod
    def forward(
        ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor, pad_to: int | None = None
    ):
        ctx.save_for_backward(inv_map)
        ctx.pad_to = pad_to
        ctx.has_pad_arg = pad_to is not None
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        grad = gather_reduce_rows(grad_sorted, inv_map, pad_to=ctx.pad_to)
        if ctx.has_pad_arg:
            return grad, None, None, None
        return grad, None, None


def _weighted_unpermute_backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    expert_out, weights, sorted_token_idx = ctx.saved_tensors
    if not grad_out.is_cuda:
        gathered = grad_out.index_select(0, sorted_token_idx)
        grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
        if not ctx.weight_grad:
            return grad_expert, None
        accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
        grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
        return grad_expert, grad_weights.to(weights.dtype)
    # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
    n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
    # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()
    grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
    grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
    if n_sorted:
        e_arg = expert_out if ctx.weight_grad else grad_expert
        dev_idx = cuda_device_index(grad_out.device)
        slots = None
        if (
            (grad_out.data_ptr() & 15) == 0
            and (e_arg.data_ptr() & 15) == 0
            and (weights.data_ptr() & 15) == 0
            and (sorted_token_idx.data_ptr() & 15) == 0
        ):
            key = (dev_idx, grad_out.dtype, weights.dtype, sorted_token_idx.dtype, hidden)
            slots = _UNPERM_BWD_FAST_CACHE.get(key)
            if slots is None:
                slots = [None]
                _UNPERM_BWD_FAST_CACHE[key] = slots
        fast_call(
            _weighted_unpermute_bwd_kernel,
            slots,
            0,
            dev_idx,
            (n_sorted, 1, 1),
            (
                grad_out,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                e_arg,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                int(ctx.weight_grad),
            ),
            _UNPERM_BWD_KWARGS,
        )
    grad_w = grad_weights.to(weights.dtype) if ctx.weight_grad else None
    return grad_expert, grad_w


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    _supports_pad_to = True

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map, pad_to: int | None = None):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.has_pad_arg = pad_to is not None
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights, pad_to=pad_to)

    @staticmethod
    def backward(ctx, grad_out):
        grad_expert, grad_w = _weighted_unpermute_backward(ctx, grad_out)
        return (grad_expert, grad_w, None, None, None) if ctx.has_pad_arg else (grad_expert, grad_w, None, None)


class MoEWeightedUnpermuteSkipForward(torch.autograd.Function):
    """Recompute-only unpermute whose forward output is discarded by ``ReplayCombineFunction``: skips the dead
    ``_gather_reduce_kernel`` launch and buffer allocation while preserving exact backward gradients."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, n_out: int):
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return torch.empty((1,), device=expert_out.device, dtype=expert_out.dtype).expand(n_out, expert_out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out):
        grad_expert, grad_w = _weighted_unpermute_backward(ctx, grad_out)
        return grad_expert, grad_w, None, None


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    if device.type == "cuda":
        pad_rows_zero(tokens, hidden + 256)
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
