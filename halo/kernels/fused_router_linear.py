"""Fused BF16-input -> FP32-output linear layer for MoE routers.

Replaces ``F.linear(flat.float(), weight.float())`` when both operands are BF16 on CUDA:
- Forward accumulates exact BF16xBF16 products in FP32 on Hopper/Ampere Tensor Cores and
  writes FP32 router logits directly (no ``[T, H]`` FP32 input copy, no SIMT FP32 GEMM).
- Backward computes ``dx`` directly in BF16 and split-K ``dw`` in FP32 without materializing
  ``flat.float()`` or ``dflat.float()``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_BLOCK_M = 64
_BLOCK_K = 64
_BLOCK_DX_K = 128
_BLOCK_DW_T = 64
_BLOCK_DW_K = 128
_MAX_SPLIT_K = 16


def fused_router_linear_enabled() -> bool:
    """Read per call so tests and A/B runs can toggle ``HALO_FUSED_ROUTER_LINEAR`` without reinstalling."""
    return env_flag("HALO_FUSED_ROUTER_LINEAR", True)


def _tile_dim(size: int, cap: int) -> int:
    return min(cap, max(16, triton.next_power_of_2(size)))


@triton.jit(do_not_specialize=["M"])
def _bf16_linear_fp32_out_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = offs_k < K
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc += tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["M"])
def _fp32_bf16_linear_bwd_dx_kernel(
    dout_ptr,
    w_ptr,
    dx_ptr,
    M,
    N,
    K,
    stride_gm,
    stride_gn,
    stride_wn,
    stride_wk,
    stride_dxm,
    stride_dxk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    m_mask = offs_m < M
    k_mask = offs_k < K

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = offs_n < N
        g_tile = tl.load(
            dout_ptr + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn,
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(g_tile, w_tile, input_precision="tf32", out_dtype=tl.float32)

    tl.store(
        dx_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :] * stride_dxk,
        acc.to(dx_ptr.dtype.element_ty),
        mask=m_mask[:, None] & k_mask[None, :],
    )


@triton.jit(do_not_specialize=["M", "rows_per_split"])
def _fp32_bf16_linear_bwd_dw_kernel(
    dout_ptr,
    x_ptr,
    dw_partial_ptr,
    M,
    N,
    K,
    rows_per_split,
    stride_gm,
    stride_gn,
    stride_xm,
    stride_xk,
    stride_dws,
    stride_dwn,
    stride_dwk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    pid_s = tl.program_id(2).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    n_mask = offs_n < N
    k_mask = offs_k < K

    m_start = pid_s * rows_per_split
    m_end = tl.minimum(M, m_start + rows_per_split)

    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for m_off in range(m_start, m_end, BLOCK_T):
        offs_m = m_off + tl.arange(0, BLOCK_T).to(tl.int64)
        m_mask = offs_m < m_end
        g_tile = tl.load(
            dout_ptr + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn,
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(tl.trans(g_tile), x_tile, input_precision="tf32", out_dtype=tl.float32)

    tl.store(
        dw_partial_ptr + pid_s * stride_dws + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk,
        acc,
        mask=n_mask[:, None] & k_mask[None, :],
    )


class _FusedBF16LinearFP32Out(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        M, K = x_c.shape
        N = w_c.shape[0]
        out = torch.empty((M, N), device=x_c.device, dtype=torch.float32)
        if M > 0 and N > 0 and K > 0:
            block_n = _tile_dim(N, 128)
            grid = (triton.cdiv(M, _BLOCK_M), triton.cdiv(N, block_n))
            _bf16_linear_fp32_out_fwd_kernel[grid](
                x_c,
                w_c,
                out,
                M,
                N,
                K,
                x_c.stride(0),
                x_c.stride(1),
                w_c.stride(0),
                w_c.stride(1),
                out.stride(0),
                out.stride(1),
                BLOCK_M=_BLOCK_M,
                BLOCK_N=block_n,
                BLOCK_K=_BLOCK_K,
                num_warps=4,
                num_stages=3,
            )
        ctx.save_for_backward(x_c if ctx.needs_input_grad[1] else None, w_c if ctx.needs_input_grad[0] else None)
        ctx.shapes = (M, N, K)
        ctx.dtypes = (x_c.dtype, w_c.dtype)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        M, N, K = ctx.shapes
        x_dtype, w_dtype = ctx.dtypes
        g_c = grad_out.contiguous()

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty((M, K), device=g_c.device, dtype=x_dtype)
            if M > 0 and N > 0 and K > 0:
                block_n = _tile_dim(N, 64)
                grid_dx = (triton.cdiv(M, _BLOCK_M), triton.cdiv(K, _BLOCK_DX_K))
                _fp32_bf16_linear_bwd_dx_kernel[grid_dx](
                    g_c,
                    w_c,
                    dx,
                    M,
                    N,
                    K,
                    g_c.stride(0),
                    g_c.stride(1),
                    w_c.stride(0),
                    w_c.stride(1),
                    dx.stride(0),
                    dx.stride(1),
                    BLOCK_M=_BLOCK_M,
                    BLOCK_N=block_n,
                    BLOCK_K=_BLOCK_DX_K,
                    num_warps=4,
                    num_stages=2,
                )

        dw = None
        if ctx.needs_input_grad[1]:
            if M == 0 or N == 0 or K == 0:
                dw = torch.zeros((N, K), device=g_c.device, dtype=w_dtype)
            else:
                split_k = min(_MAX_SPLIT_K, max(1, M // 1024))
                rows_per_split = triton.cdiv(M, split_k)
                dw_partial = torch.empty((split_k, N, K), device=g_c.device, dtype=torch.float32)
                block_n = _tile_dim(N, 64)
                grid_dw = (triton.cdiv(N, block_n), triton.cdiv(K, _BLOCK_DW_K), split_k)
                _fp32_bf16_linear_bwd_dw_kernel[grid_dw](
                    g_c,
                    x_c,
                    dw_partial,
                    M,
                    N,
                    K,
                    rows_per_split,
                    g_c.stride(0),
                    g_c.stride(1),
                    x_c.stride(0),
                    x_c.stride(1),
                    dw_partial.stride(0),
                    dw_partial.stride(1),
                    dw_partial.stride(2),
                    BLOCK_N=block_n,
                    BLOCK_K=_BLOCK_DW_K,
                    BLOCK_T=_BLOCK_DW_T,
                    num_warps=4,
                    num_stages=2,
                )
                dw = (dw_partial[0] if split_k == 1 else dw_partial.sum(dim=0)).to(w_dtype)

        return dx, dw


def fused_bf16_linear_fp32_out(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.linear(x.float(), weight.float())`` via fused BF16->FP32 Triton kernels on CUDA, else eager FP32."""
    if (
        fused_router_linear_enabled()
        and x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.ndim == 2
        and weight.ndim == 2
        and type(x) is torch.Tensor
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
    ):
        return _FusedBF16LinearFP32Out.apply(x, weight)
    with torch.amp.autocast("cuda", enabled=False):
        return F.linear(x.float(), weight.float())


def warm_fused_router_linear_kernels(device: torch.device, hidden_size: int, num_experts: int) -> None:
    """Compile forward and backward fused BF16->FP32 router linear kernels at model load. Rank-local."""
    if not fused_router_linear_enabled() or device.type != "cuda":
        return
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        x = torch.zeros((16, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.zeros((num_experts, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
        torch.autograd.grad(_FusedBF16LinearFP32Out.apply(x, w).sum(), (x, w))
