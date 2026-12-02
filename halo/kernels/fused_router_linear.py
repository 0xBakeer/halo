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
from halo.kernels.triton_launch import cuda_device_index, fast_call

_BLOCK_M = 128
_BLOCK_K = 64
_SCATTER_ROWS = 4
_FWD_FAST_CACHE: dict[tuple, list] = {}
_SCATTER_FAST_CACHE: dict[tuple, list] = {}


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


@triton.jit(do_not_specialize=["M", "stride_gm", "stride_im"])
def _scatter_router_grad_kernel(
    grad_sel_ptr,
    idx_ptr,
    out_ptr,
    M,
    N,
    stride_gm,
    stride_im,
    BLOCK_N: tl.constexpr,
    K_TOP: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.arange(0, BLOCK_N).to(tl.int64)
    col_mask = cols < N
    zeros = tl.zeros((BLOCK_N,), dtype=out_ptr.dtype.element_ty)
    for r in tl.static_range(ROWS):
        row = row0 + r
        if row < M:
            out_base = out_ptr + row * N
            tl.store(out_base + cols, zeros, mask=col_mask)
            g_base = grad_sel_ptr + row * stride_gm
            i_base = idx_ptr + row * stride_im
            for k in tl.static_range(K_TOP):
                e = tl.load(i_base + k).to(tl.int64)
                g = tl.load(g_base + k).to(out_ptr.dtype.element_ty)
                tl.store(out_base + e, g)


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
            dev_idx = cuda_device_index(x_c.device)
            slots = None
            if (x_c.data_ptr() & 15) == 0 and (w_c.data_ptr() & 15) == 0:
                key = (dev_idx, x_c.dtype, w_c.dtype, N, K)
                slots = _FWD_FAST_CACHE.get(key)
                if slots is None:
                    slots = [None]
                    _FWD_FAST_CACHE[key] = slots
            fast_call(
                _bf16_linear_fp32_out_fwd_kernel,
                slots,
                0,
                dev_idx,
                (triton.cdiv(M, _BLOCK_M), triton.cdiv(N, block_n), 1),
                (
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
                ),
                {"BLOCK_M": _BLOCK_M, "BLOCK_N": block_n, "BLOCK_K": _BLOCK_K, "num_warps": 4, "num_stages": 3},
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


class _FusedRouterSelectedRecompute(torch.autograd.Function):
    """GC-recompute router replay: returns Pass-1 selected ``[M, top_k]`` logits without re-running the
    ``[M, K] @ [N, K]^T`` router GEMM, then scatters ``grad_selected`` into ``[M, N]`` BF16 for exact cuBLAS
    ``dx`` and ``dw`` backward GEMMs."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        topk_indices: torch.Tensor,
        cached_selected_logits: torch.Tensor,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        idx_c = topk_indices.contiguous()
        M, K = x_c.shape
        N = w_c.shape[0]
        ctx.save_for_backward(
            x_c if ctx.needs_input_grad[1] else None,
            w_c if ctx.needs_input_grad[0] else None,
            idx_c,
        )
        ctx.shapes = (M, N, K)
        ctx.dtypes = (x_c.dtype, w_c.dtype)
        return cached_selected_logits.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_selected: torch.Tensor):
        x_c, w_c, idx_c = ctx.saved_tensors
        M, N, K = ctx.shapes
        x_dtype, w_dtype = ctx.dtypes

        grad_sel = grad_selected if grad_selected.stride(-1) == 1 else grad_selected.contiguous()
        k_top = idx_c.shape[1]
        if M > 0 and N > 0 and K > 0:
            if N <= 1024 and k_top > 0:
                g_bf16 = torch.empty((M, N), device=grad_sel.device, dtype=x_dtype)
                block_n = triton.next_power_of_2(N)
                dev_idx = cuda_device_index(grad_sel.device)
                slots = None
                if (grad_sel.data_ptr() & 15) == 0 and (idx_c.data_ptr() & 15) == 0:
                    key = (dev_idx, grad_sel.dtype, idx_c.dtype, x_dtype, N, k_top)
                    slots = _SCATTER_FAST_CACHE.get(key)
                    if slots is None:
                        slots = [None]
                        _SCATTER_FAST_CACHE[key] = slots
                fast_call(
                    _scatter_router_grad_kernel,
                    slots,
                    0,
                    dev_idx,
                    (triton.cdiv(M, _SCATTER_ROWS), 1, 1),
                    (grad_sel, idx_c, g_bf16, M, N, grad_sel.stride(0), idx_c.stride(0)),
                    {"BLOCK_N": block_n, "K_TOP": k_top, "ROWS": _SCATTER_ROWS},
                )
            else:
                g_bf16 = torch.zeros((M, N), device=grad_sel.device, dtype=x_dtype)
                g_bf16.scatter_(1, idx_c, grad_sel.to(x_dtype))
            dx = torch.mm(g_bf16, w_c) if ctx.needs_input_grad[0] else None
            dw = torch.mm(g_bf16.t(), x_c) if ctx.needs_input_grad[1] else None
        else:
            dx = torch.empty((M, K), device=grad_sel.device, dtype=x_dtype) if ctx.needs_input_grad[0] else None
            dw = torch.zeros((N, K), device=grad_sel.device, dtype=w_dtype) if ctx.needs_input_grad[1] else None

        return dx, dw, None, None


def fused_router_selected_recompute(
    x: torch.Tensor,
    weight: torch.Tensor,
    topk_indices: torch.Tensor,
    cached_selected_logits: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact GC-recompute bypass for ``_FusedBF16LinearFP32Out(x, weight).gather(1, topk_indices)``."""
    return _FusedRouterSelectedRecompute.apply(x, weight, topk_indices, cached_selected_logits)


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


def warm_fused_router_linear_kernels(
    device: torch.device, hidden_size: int, num_experts: int, *, top_k: int | None = None
) -> None:
    """Compile forward fused BF16->FP32 router linear and selected-recompute scatter kernels at model load. Rank-local."""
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
        if top_k is not None and 0 < top_k <= num_experts:
            idx = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0).expand(16, top_k).contiguous()
            sel = torch.zeros((16, top_k), device=device, dtype=torch.float32)
            torch.autograd.grad(_FusedRouterSelectedRecompute.apply(x, w, idx, sel).sum(), (x, w))
