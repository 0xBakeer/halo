"""Single-pass Triton Gemma-mode RMSNorm (``(x * rsqrt(mean(x^2) + eps) * w).to(dtype)``).

Fuses the backward ``dx`` and split-row ``dw`` accumulation into one HBM pass so every layer's pre-norm avoids a
second full-activation read (PyTorch's separate ``GammaBetaBackwardCUDAKernel``) while preserving 16-byte vectorized
loads/stores and deterministic bit-reproducible weight gradients.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_MAX_HIDDEN = 4096
_FWD_ROWS_PER_CTA = 4
_BWD_SPLITS = 256


def fused_rms_norm_enabled() -> bool:
    """Read per call so tests and A/B runs can toggle ``HALO_FUSED_RMS_NORM`` without reinstalling."""
    return env_flag("HALO_FUSED_RMS_NORM", True)


@triton.jit(do_not_specialize=["rows"])
def _rms_norm_gemma_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    rows,
    stride_xr,
    stride_or,
    hidden,
    eps,
    BLOCK: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    row_tile = tl.program_id(0).to(tl.int64)
    row_start = row_tile * ROWS_PER_CTA
    row_end = tl.minimum(row_start + ROWS_PER_CTA, rows.to(tl.int64))

    cols = tl.arange(0, BLOCK).to(tl.int64)
    mask = cols < hidden
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out_dtype = out_ptr.dtype.element_ty

    for row in range(row_start, row_end):
        x = tl.load(x_ptr + row * stride_xr + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(out_ptr + row * stride_or + cols, (x * rstd * w).to(out_dtype), mask=mask)


@triton.jit(do_not_specialize=["rows", "rows_per_split"])
def _rms_norm_gemma_bwd_dx_dw_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    rows,
    rows_per_split,
    stride_dyr,
    stride_xr,
    stride_dxr,
    hidden,
    COMPUTE_DW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    split = tl.program_id(0).to(tl.int64)
    row_start = split * rows_per_split
    row_end = tl.minimum(row_start + rows_per_split, rows.to(tl.int64))

    cols = tl.arange(0, BLOCK).to(tl.int64)
    mask = cols < hidden
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dx_dtype = dx_ptr.dtype.element_ty
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for row in range(row_start, row_end):
        rstd = tl.load(rstd_ptr + row)
        dy = tl.load(dy_ptr + row * stride_dyr + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_xr + cols, mask=mask, other=0.0).to(tl.float32)
        dy_w = dy * w
        coeff = rstd * rstd * rstd * tl.sum(dy_w * x, axis=0) / hidden
        dx = dy_w * rstd - x * coeff
        tl.store(dx_ptr + row * stride_dxr + cols, dx.to(dx_dtype), mask=mask)
        if COMPUTE_DW:
            dw_acc += dy * (x * rstd)

    if COMPUTE_DW:
        tl.store(partial_dw_ptr + split * hidden + cols, dw_acc, mask=mask)


def _num_warps_for(block: int) -> int:
    if block >= 4096:
        return 8
    if block >= 1024:
        return 4
    return 2


def _as_2d_last_contiguous(tensor: torch.Tensor, hidden: int) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.dim() == 2:
        return tensor
    try:
        return tensor.view(-1, hidden)
    except RuntimeError:
        return tensor.contiguous().view(-1, hidden)


class _FusedRMSNormGemma(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        hidden = weight.numel()
        x_2d = _as_2d_last_contiguous(x, hidden)
        if any(ctx.needs_input_grad[:2]) and x_2d.stride(0) > hidden:
            x_2d = x_2d.clone(memory_format=torch.contiguous_format)
        w_c = weight.contiguous()
        rows = x_2d.shape[0]
        out = torch.empty((rows, hidden), device=x_2d.device, dtype=x_2d.dtype)
        rstd = torch.empty((rows,), device=x_2d.device, dtype=torch.float32)
        if rows > 0:
            block = max(16, triton.next_power_of_2(hidden))
            x_stride = hidden if rows == 1 else x_2d.stride(0)
            o_stride = hidden if rows == 1 else out.stride(0)
            _rms_norm_gemma_fwd_kernel[(triton.cdiv(rows, _FWD_ROWS_PER_CTA),)](
                x_2d,
                w_c,
                out,
                rstd,
                rows,
                x_stride,
                o_stride,
                hidden,
                eps,
                BLOCK=block,
                ROWS_PER_CTA=_FWD_ROWS_PER_CTA,
                num_warps=_num_warps_for(block),
            )
        ctx.save_for_backward(x_2d, w_c, rstd)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_c, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        rows, hidden = x_2d.shape
        dy_2d = _as_2d_last_contiguous(grad_out, hidden)
        if dy_2d.stride(0) > hidden:
            dy_2d = dy_2d.clone(memory_format=torch.contiguous_format)
        dx = torch.empty((rows, hidden), device=x_2d.device, dtype=x_2d.dtype)
        need_dw = bool(ctx.needs_input_grad[1])
        dweight = None
        if rows > 0:
            block = max(16, triton.next_power_of_2(hidden))
            splits = min(_BWD_SPLITS, max(1, rows))
            rows_per_split = triton.cdiv(rows, splits)
            partial_dw = (
                torch.empty((splits, hidden), device=x_2d.device, dtype=torch.float32)
                if need_dw
                else torch.empty((1,), device=x_2d.device, dtype=torch.float32)
            )
            dy_stride = hidden if rows == 1 else dy_2d.stride(0)
            x_stride = hidden if rows == 1 else x_2d.stride(0)
            dx_stride = hidden if rows == 1 else dx.stride(0)
            _rms_norm_gemma_bwd_dx_dw_kernel[(splits,)](
                dy_2d,
                x_2d,
                w_c,
                rstd,
                dx,
                partial_dw,
                rows,
                rows_per_split,
                dy_stride,
                x_stride,
                dx_stride,
                hidden,
                COMPUTE_DW=need_dw,
                BLOCK=block,
                num_warps=_num_warps_for(block),
            )
            if need_dw:
                dweight = partial_dw.sum(dim=0).to(w_c.dtype).view(w_c.shape)
        elif need_dw:
            dweight = torch.zeros_like(w_c)
        return dx.view(orig_shape), dweight, None


def fused_rms_norm_gemma(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-pass Triton Gemma-mode RMSNorm on CUDA (``hidden <= 4096``), else ``F.rms_norm``."""
    hidden = weight.numel()
    if (
        fused_rms_norm_enabled()
        and x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and hidden <= _MAX_HIDDEN
        and type(x) is torch.Tensor
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
    ):
        return _FusedRMSNormGemma.apply(x, weight, eps)
    return torch.nn.functional.rms_norm(x, (hidden,), weight, eps)


def warm_fused_rms_norm_gemma_kernels(
    device: torch.device, dtype: torch.dtype, hidden: int, eps: float, weight_requires_grad: bool = True
) -> None:
    """Compile forward and backward single-pass Gemma RMSNorm kernels at model load. Rank-local."""
    if not fused_rms_norm_enabled() or device.type != "cuda" or dtype != torch.bfloat16 or hidden > _MAX_HIDDEN:
        return
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        rows = 3 * _BWD_SPLITS
        x = torch.zeros((1, rows, hidden), device=device, dtype=dtype, requires_grad=True)
        w = torch.ones((hidden,), device=device, dtype=dtype, requires_grad=weight_requires_grad)
        out = _FusedRMSNormGemma.apply(x, w, eps)
        targets = (x, w) if weight_requires_grad else (x,)
        torch.autograd.grad(out, targets, torch.ones_like(out))
