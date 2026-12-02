"""Fused Triton squared-ReLU (``relu(x)^2``) for gateless MoE experts and Nemotron-H MLPs.
Computes in fp32 and stores back in the input dtype without autocast's fp32 upcast, while
propagating NaNs identically to ``F.relu(x).square()``."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

logger = logging.getLogger(__name__)

_BLOCK_M = 512
_ROWS = 8
_BLOCK_1D = 2048
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def fused_relu2_enabled() -> bool:
    """Read per call so tests and A/B runs can toggle ``HALO_FUSED_RELU2`` without reinstalling."""
    return env_flag("HALO_FUSED_RELU2", True)


def relu2_eager(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x).square()


def is_relu2_activation(act_fn: object) -> bool:
    """Bit-exact behavioral probe against ``F.relu(x).square()`` over the signed probe vector."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = relu2_eager(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against relu2; treating it as non-relu2.")
        return False


# 1D vectorized fast path for contiguous inputs: one compiled binary per dtype serves every width/row count
# with 128-bit vectorized loads/stores (pid * BLOCK is statically aligned to BLOCK, avoiding the stride cliff).
@triton.jit(do_not_specialize=["n_elements"])
def _relu2_fwd_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    relu = tl.where((x > 0.0) | (x != x), x, 0.0)
    tl.store(out_ptr + offs, relu * relu, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_kernel(
    x_ptr,
    dout_ptr,
    dx_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx = tl.where((x > 0.0) | (x != x), 2.0 * x * dout, 0.0)
    tl.store(dx_ptr + offs, dx, mask=mask)


# Unspecialized 2D fallback for non-contiguous views.
@triton.jit(do_not_specialize=["n_rows", "width", "stride_x"])
def _relu2_fwd_2d_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    width,
    stride_x,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        # Propagate NaNs (x != x) instead of zeroing them, matching F.relu(x).square().
        relu = tl.where((x > 0.0) | (x != x), x, 0.0)
        tl.store(out_ptr + row * width + cols, relu * relu, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "width", "stride_x", "stride_dout"])
def _relu2_bwd_2d_kernel(
    x_ptr,
    dout_ptr,
    dx_ptr,
    n_rows,
    width,
    stride_x,
    stride_dout,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
        dx = tl.where((x > 0.0) | (x != x), 2.0 * x * dout, 0.0)
        tl.store(dx_ptr + row * width + cols, dx, mask=mask)


def _as_rows(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.ndim == 2:
        return tensor
    try:
        return tensor.view(-1, tensor.shape[-1])
    except RuntimeError:
        return tensor.contiguous().view(-1, tensor.shape[-1])


class _FusedReLU2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        if x.is_contiguous():
            n_elements = x.numel()
            out = torch.empty_like(x)
            if n_elements > 0:
                grid = (triton.cdiv(n_elements, _BLOCK_1D),)
                _relu2_fwd_kernel[grid](x, out, n_elements, BLOCK=_BLOCK_1D, num_warps=8)
            ctx.save_for_backward(x)
            ctx.shape = shape
            return out
        x2d = _as_rows(x)
        n_rows, width = x2d.shape
        out = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _ROWS), triton.cdiv(width, _BLOCK_M))
            _relu2_fwd_2d_kernel[grid](x2d, out, n_rows, width, x2d.stride(0), BLOCK_M=_BLOCK_M, ROWS=_ROWS)
        ctx.save_for_backward(x2d)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (saved_x,) = ctx.saved_tensors
        if saved_x.is_contiguous() and grad_out.is_contiguous():
            n_elements = saved_x.numel()
            dx = torch.empty_like(saved_x)
            if n_elements > 0:
                grid = (triton.cdiv(n_elements, _BLOCK_1D),)
                _relu2_bwd_kernel[grid](saved_x, grad_out, dx, n_elements, BLOCK=_BLOCK_1D, num_warps=8)
            return dx
        x2d = _as_rows(saved_x)
        n_rows, width = x2d.shape
        dout2d = _as_rows(grad_out)
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(n_rows, _ROWS), triton.cdiv(width, _BLOCK_M))
            _relu2_bwd_2d_kernel[grid](
                x2d, dout2d, dx, n_rows, width, x2d.stride(0), dout2d.stride(0), BLOCK_M=_BLOCK_M, ROWS=_ROWS
            )
        return dx.view(ctx.shape)


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    """``relu(x)^2`` returning ``x.dtype`` via fused Triton kernels on CUDA, or eager off CUDA / ``HALO_FUSED_RELU2=0``."""
    if x.is_cuda and fused_relu2_enabled():
        return _FusedReLU2.apply(x)
    with torch.autocast(x.device.type, enabled=False):
        return relu2_eager(x)


def warm_fused_relu2_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile forward and backward fused relu2 Triton kernels at model load. Rank-local."""
    if not fused_relu2_enabled():
        return
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        x = torch.zeros((16, width), device=device, dtype=dtype, requires_grad=True)
        out = _FusedReLU2.apply(x)
        # Pass a contiguous grad_output matching training backward (grouped_mm / nn.Linear) so the 1D backward warms.
        torch.autograd.grad(out, x, grad_outputs=torch.ones_like(out))
