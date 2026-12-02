"""Fused BF16-input -> FP32-output linear layer for MoE routers.

Replaces ``F.linear(flat.float(), weight.float())`` when both operands are BF16 on CUDA:
- Forward accumulates exact BF16xBF16 products in FP32 on Hopper/Ampere Tensor Cores and
  writes FP32 router logits directly (no ``[T, H]`` FP32 input copy, no SIMT FP32 GEMM).
- Backward casts only the small ``[T, E]`` upstream router gradient to BF16 and runs cuBLAS
  BF16 Tensor Core GEMMs for ``dx`` and ``dw`` directly into BF16 without materializing
  ``flat.float()`` or ``dflat.float()``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_BLOCK_M = 128
_BLOCK_K = 64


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

        g_bf16 = grad_out.to(x_dtype)
        dx = None
        if ctx.needs_input_grad[0]:
            if M > 0 and N > 0 and K > 0:
                dx = torch.mm(g_bf16, w_c)
            else:
                dx = torch.empty((M, K), device=grad_out.device, dtype=x_dtype)

        dw = None
        if ctx.needs_input_grad[1]:
            if M > 0 and N > 0 and K > 0:
                dw = torch.mm(g_bf16.t(), x_c)
            else:
                dw = torch.zeros((N, K), device=grad_out.device, dtype=w_dtype)

        return dx, dw


def fused_bf16_linear_fp32_out(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.linear(x.float(), weight.float())`` via fused BF16->FP32 Triton fwd + cuBLAS BF16 bwd on CUDA, else eager FP32."""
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
    """Compile forward fused BF16->FP32 router linear kernel at model load. Rank-local."""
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
