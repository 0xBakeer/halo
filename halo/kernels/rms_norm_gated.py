"""Triton kernels for per-group gated RMSNorm (``weight * rms_norm_group(x * silu(gate))``).
Every (row, group) runs in one program with deterministic split-row weight-gradient reduction and no
atomics, supporting Nemotron-H's grouped Mamba-2 norm across arbitrary row counts."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_MAX_BLOCK = 1024
_DWEIGHT_SPLITS = 128
_FWD_ROWS_PER_CTA = 4


def _group_block(group_size: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(group_size))


@triton.jit(do_not_specialize=["rows"])
def _grouped_rms_norm_gated_fwd_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    rows,
    stride_xr,
    stride_gr,
    stride_or,
    num_groups,
    group_size,
    eps,
    HAS_GATE: tl.constexpr,
    CAST_BEFORE_WEIGHT: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    row_tile = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    row_start = row_tile * ROWS_PER_CTA
    row_end = tl.minimum(row_start + ROWS_PER_CTA, rows.to(tl.int64))
    g_col_off = group * group_size

    x_dtype = x_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty

    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < group_size
        w = tl.load(weight_ptr + g_col_off + cols, mask=mask, other=0.0).to(tl.float32)
        for row in range(row_start, row_end):
            x_base = row * stride_xr + g_col_off
            g_base = row * stride_gr + g_col_off
            o_base = row * stride_or + g_col_off
            x = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                z = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
                u = x * (z * tl.sigmoid(z))
            else:
                u = x
            rstd = tl.rsqrt(tl.sum(u * u, axis=0) / group_size + eps)
            tl.store(rstd_ptr + row * num_groups + group, rstd)
            normed = u * rstd
            if CAST_BEFORE_WEIGHT:
                normed = normed.to(x_dtype).to(tl.float32)
            tl.store(out_ptr + o_base + cols, (w * normed).to(out_dtype), mask=mask)
        return

    for row in range(row_start, row_end):
        x_base = row * stride_xr + g_col_off
        g_base = row * stride_gr + g_col_off
        o_base = row * stride_or + g_col_off
        squares = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, group_size, BLOCK):
            cols = start + tl.arange(0, BLOCK).to(tl.int64)
            mask = cols < group_size
            x = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                z = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
                u = x * (z * tl.sigmoid(z))
            else:
                u = x
            squares += u * u

        rstd = tl.rsqrt(tl.sum(squares, axis=0) / group_size + eps)
        tl.store(rstd_ptr + row * num_groups + group, rstd)

        for start in range(0, group_size, BLOCK):
            cols = start + tl.arange(0, BLOCK).to(tl.int64)
            mask = cols < group_size
            x = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                z = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
                u = x * (z * tl.sigmoid(z))
            else:
                u = x
            normed = u * rstd
            if CAST_BEFORE_WEIGHT:
                normed = normed.to(x_dtype).to(tl.float32)
            w = tl.load(weight_ptr + g_col_off + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + o_base + cols, (w * normed).to(out_dtype), mask=mask)


@triton.jit(do_not_specialize=["rows", "rows_per_split"])
def _grouped_rms_norm_gated_bwd_dx_dw_kernel(
    dy_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    partial_dw_ptr,
    rows,
    rows_per_split,
    stride_dyr,
    stride_xr,
    stride_gr,
    stride_dxr,
    stride_dgr,
    hidden,
    num_groups,
    group_size,
    HAS_GATE: tl.constexpr,
    CAST_BEFORE_WEIGHT: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    split = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    row_start = split * rows_per_split
    row_end = tl.minimum(row_start + rows_per_split, rows.to(tl.int64))
    g_col_off = group * group_size

    cols = tl.arange(0, BLOCK).to(tl.int64)
    mask = cols < group_size
    w = tl.load(weight_ptr + g_col_off + cols, mask=mask, other=0.0).to(tl.float32)
    x_dtype = x_ptr.dtype.element_ty
    dx_dtype = dx_ptr.dtype.element_ty
    dg_dtype = dgate_ptr.dtype.element_ty if HAS_GATE else dx_dtype
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for row in range(row_start, row_end):
        rstd = tl.load(rstd_ptr + row * num_groups + group)
        dy = tl.load(dy_ptr + row * stride_dyr + g_col_off + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_xr + g_col_off + cols, mask=mask, other=0.0).to(tl.float32)
        dy_w = dy * w
        if HAS_GATE:
            z = tl.load(gate_ptr + row * stride_gr + g_col_off + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(z)
            silu_z = z * sig
            u = x * silu_z
            coeff = rstd * rstd * rstd * tl.sum(dy_w * u, axis=0) / group_size
            du = dy_w * rstd - u * coeff
            dx = du * silu_z
            dgate = du * x * (sig * (1.0 + z * (1.0 - sig)))
            tl.store(dx_ptr + row * stride_dxr + g_col_off + cols, dx.to(dx_dtype), mask=mask)
            tl.store(dgate_ptr + row * stride_dgr + g_col_off + cols, dgate.to(dg_dtype), mask=mask)
        else:
            u = x
            coeff = rstd * rstd * rstd * tl.sum(dy_w * u, axis=0) / group_size
            du = dy_w * rstd - u * coeff
            tl.store(dx_ptr + row * stride_dxr + g_col_off + cols, du.to(dx_dtype), mask=mask)
        if COMPUTE_DW:
            normed = u * rstd
            if CAST_BEFORE_WEIGHT:
                normed = normed.to(x_dtype).to(tl.float32)
            dw_acc += dy * normed

    if COMPUTE_DW:
        tl.store(partial_dw_ptr + split * hidden + g_col_off + cols, dw_acc, mask=mask)


@triton.jit
def _grouped_rms_norm_gated_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    stride_dyr,
    stride_xr,
    stride_gr,
    stride_dxr,
    stride_dgr,
    num_groups,
    group_size,
    HAS_GATE: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // num_groups
    group = pid - row * num_groups
    dy_base = row * stride_dyr + group * group_size
    x_base = row * stride_xr + group * group_size
    g_base = row * stride_gr + group * group_size
    dx_base = row * stride_dxr + group * group_size
    dg_base = row * stride_dgr + group * group_size
    w_base = group * group_size

    rstd = tl.load(rstd_ptr + pid)
    dx_dtype = dx_ptr.dtype.element_ty
    dg_dtype = dgate_ptr.dtype.element_ty if HAS_GATE else dx_dtype

    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < group_size
        dy = tl.load(dy_ptr + dy_base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0).to(tl.float32)
        dy_w = dy * w
        if HAS_GATE:
            z = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(z)
            silu_z = z * sig
            u = x * silu_z
            coeff = rstd * rstd * rstd * tl.sum(dy_w * u, axis=0) / group_size
            du = dy_w * rstd - u * coeff
            dx = du * silu_z
            dgate = du * x * (sig * (1.0 + z * (1.0 - sig)))
            tl.store(dx_ptr + dx_base + cols, dx.to(dx_dtype), mask=mask)
            tl.store(dgate_ptr + dg_base + cols, dgate.to(dg_dtype), mask=mask)
        else:
            coeff = rstd * rstd * rstd * tl.sum(dy_w * x, axis=0) / group_size
            du = dy_w * rstd - x * coeff
            tl.store(dx_ptr + dx_base + cols, du.to(dx_dtype), mask=mask)
        return

    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, group_size, BLOCK):
        cols = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < group_size
        dy = tl.load(dy_ptr + dy_base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            z = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
            u = x * (z * tl.sigmoid(z))
        else:
            u = x
        dot += (dy * w) * u

    coeff = rstd * rstd * rstd * tl.sum(dot, axis=0) / group_size

    for start in range(0, group_size, BLOCK):
        cols = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < group_size
        dy = tl.load(dy_ptr + dy_base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            z = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(z)
            silu_z = z * sig
            u = x * silu_z
            du = (dy * w) * rstd - u * coeff
            dx = du * silu_z
            dgate = du * x * (sig * (1.0 + z * (1.0 - sig)))
            tl.store(dx_ptr + dx_base + cols, dx.to(dx_dtype), mask=mask)
            tl.store(dgate_ptr + dg_base + cols, dgate.to(dg_dtype), mask=mask)
        else:
            du = (dy * w) * rstd - x * coeff
            tl.store(dx_ptr + dx_base + cols, du.to(dx_dtype), mask=mask)


@triton.jit(do_not_specialize=["rows", "rows_per_split"])
def _grouped_rms_norm_gated_bwd_dw_partial_kernel(
    dy_ptr,
    x_ptr,
    gate_ptr,
    rstd_ptr,
    partial_dw_ptr,
    stride_dyr,
    stride_xr,
    stride_gr,
    rows,
    hidden,
    num_groups,
    group_size,
    rows_per_split,
    HAS_GATE: tl.constexpr,
    CAST_BEFORE_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    split = tl.program_id(0)
    col_tile = tl.program_id(1).to(tl.int64)
    cols = col_tile * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = cols < hidden
    groups = cols // group_size
    x_dtype = x_ptr.dtype.element_ty

    row_start = split * rows_per_split
    row_end = tl.minimum(row_start + rows_per_split, rows)
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for row in range(row_start, row_end):
        row_i64 = row.to(tl.int64)
        rstd = tl.load(rstd_ptr + row_i64 * num_groups + groups, mask=mask, other=0.0)
        dy = tl.load(dy_ptr + row_i64 * stride_dyr + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row_i64 * stride_xr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            z = tl.load(gate_ptr + row_i64 * stride_gr + cols, mask=mask, other=0.0).to(tl.float32)
            u = x * (z * tl.sigmoid(z))
        else:
            u = x
        normed = u * rstd
        if CAST_BEFORE_WEIGHT:
            normed = normed.to(x_dtype).to(tl.float32)
        acc += dy * normed

    tl.store(partial_dw_ptr + split.to(tl.int64) * hidden + cols, acc, mask=mask)


def _as_2d_last_contiguous(tensor: torch.Tensor, hidden: int) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.dim() == 2:
        return tensor
    try:
        return tensor.view(-1, hidden)
    except RuntimeError:
        return tensor.contiguous().view(-1, hidden)


class _GroupedRMSNormGated(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate: torch.Tensor | None,
        weight: torch.Tensor,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        hidden = weight.numel()
        if group_size < 1 or hidden % group_size != 0:
            raise ValueError(f"hidden size {hidden} does not divide evenly into group_size {group_size}")
        if x.shape[-1] != hidden:
            raise ValueError(f"expected last dim {hidden}, got {x.shape[-1]}")
        if gate is not None and gate.shape != x.shape:
            raise ValueError(f"gate shape {tuple(gate.shape)} does not match x shape {tuple(x.shape)}")

        orig_shape = x.shape
        x_2d = _as_2d_last_contiguous(x, hidden)
        g_2d = _as_2d_last_contiguous(gate, hidden) if gate is not None else x_2d
        needs_bwd = torch.is_grad_enabled() and (
            x.requires_grad or (gate is not None and gate.requires_grad) or weight.requires_grad
        )
        # Compact a strided view (e.g. a split of in_proj's output) only when autograd saves it for backward, so
        # saved_tensors does not pin projected_states without paying a copy during no_grad / GC pass 1.
        # Use clone(contiguous_format) because PyTorch treats 1-row strided views as contiguous (no-op on .contiguous()).
        if needs_bwd and gate is not None and g_2d.stride(0) > hidden:
            g_2d = g_2d.clone(memory_format=torch.contiguous_format)
        weight_c = weight.contiguous()
        rows = x_2d.shape[0]
        num_groups = hidden // group_size
        out_dtype = torch.promote_types(weight_c.dtype, x_2d.dtype)
        out = torch.empty((rows, hidden), device=x_2d.device, dtype=out_dtype)
        rstd = torch.empty((rows * num_groups,), device=x_2d.device, dtype=torch.float32)

        x_stride = hidden if rows == 1 else x_2d.stride(0)
        g_stride = hidden if rows == 1 else g_2d.stride(0)
        o_stride = hidden if rows == 1 else out.stride(0)
        block = _group_block(group_size)
        _grouped_rms_norm_gated_fwd_kernel[(triton.cdiv(rows, _FWD_ROWS_PER_CTA), num_groups)](
            x_2d,
            g_2d,
            weight_c,
            out,
            rstd,
            rows,
            x_stride,
            g_stride,
            o_stride,
            num_groups,
            group_size,
            eps,
            HAS_GATE=gate is not None,
            CAST_BEFORE_WEIGHT=x_2d.dtype != torch.float32,
            SINGLE_PASS=group_size <= block,
            BLOCK=block,
            ROWS_PER_CTA=_FWD_ROWS_PER_CTA,
            num_warps=4,
        )
        ctx.save_for_backward(x_2d, g_2d if gate is not None else None, weight_c, rstd)
        ctx.orig_shape = orig_shape
        ctx.group_size = group_size
        ctx.has_gate = gate is not None
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, g_2d, weight_c, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        group_size = ctx.group_size
        has_gate = ctx.has_gate
        rows, hidden = x_2d.shape
        num_groups = hidden // group_size

        dy_2d = _as_2d_last_contiguous(grad_out, hidden)
        dx = torch.empty((rows, hidden), device=x_2d.device, dtype=x_2d.dtype)
        dgate = torch.empty((rows, hidden), device=x_2d.device, dtype=g_2d.dtype) if has_gate else dx
        g_arg = g_2d if has_gate else x_2d

        block = _group_block(group_size)
        single_pass = group_size <= block
        need_dw = bool(ctx.needs_input_grad[2])
        dweight = None

        dy_stride = hidden if rows == 1 else dy_2d.stride(0)
        x_stride = hidden if rows == 1 else x_2d.stride(0)
        g_stride = hidden if rows == 1 else g_arg.stride(0)
        dx_stride = hidden if rows == 1 else dx.stride(0)
        dg_stride = hidden if rows == 1 else dgate.stride(0)

        if single_pass:
            splits = min(_DWEIGHT_SPLITS, max(1, rows))
            rows_per_split = triton.cdiv(rows, splits)
            partial_dw = (
                torch.empty((splits, hidden), device=x_2d.device, dtype=torch.float32)
                if need_dw
                else torch.empty((1,), device=x_2d.device, dtype=torch.float32)
            )
            _grouped_rms_norm_gated_bwd_dx_dw_kernel[(splits, num_groups)](
                dy_2d,
                x_2d,
                g_arg,
                weight_c,
                rstd,
                dx,
                dgate,
                partial_dw,
                rows,
                rows_per_split,
                dy_stride,
                x_stride,
                g_stride,
                dx_stride,
                dg_stride,
                hidden,
                num_groups,
                group_size,
                HAS_GATE=has_gate,
                CAST_BEFORE_WEIGHT=x_2d.dtype != torch.float32,
                COMPUTE_DW=need_dw,
                BLOCK=block,
                num_warps=4,
            )
            if need_dw:
                dweight = partial_dw.sum(dim=0).to(weight_c.dtype).view(weight_c.shape)
            return dx.view(orig_shape), dgate.view(orig_shape) if has_gate else None, dweight, None, None

        _grouped_rms_norm_gated_bwd_dx_kernel[(rows * num_groups,)](
            dy_2d,
            x_2d,
            g_arg,
            weight_c,
            rstd,
            dx,
            dgate,
            dy_2d.stride(0),
            x_2d.stride(0),
            g_arg.stride(0),
            dx.stride(0),
            dgate.stride(0),
            num_groups,
            group_size,
            HAS_GATE=has_gate,
            SINGLE_PASS=False,
            BLOCK=block,
            num_warps=4,
        )

        if need_dw:
            splits = min(_DWEIGHT_SPLITS, max(1, rows))
            rows_per_split = triton.cdiv(rows, splits)
            partial_dw = torch.empty((splits, hidden), device=x_2d.device, dtype=torch.float32)
            block_c = min(256, triton.next_power_of_2(hidden))
            grid = (splits, triton.cdiv(hidden, block_c))
            _grouped_rms_norm_gated_bwd_dw_partial_kernel[grid](
                dy_2d,
                x_2d,
                g_arg,
                rstd,
                partial_dw,
                dy_2d.stride(0),
                x_2d.stride(0),
                g_arg.stride(0),
                rows,
                hidden,
                num_groups,
                group_size,
                rows_per_split,
                HAS_GATE=has_gate,
                CAST_BEFORE_WEIGHT=x_2d.dtype != torch.float32,
                BLOCK_C=block_c,
                num_warps=4,
            )
            dweight = partial_dw.sum(dim=0).to(weight_c.dtype).view(weight_c.shape)

        return dx.view(orig_shape), dgate.view(orig_shape) if has_gate else None, dweight, None, None


def grouped_rms_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    """``weight * rms_norm_group(x * silu(gate), group_size, eps)`` computed in fp32 per group."""
    return _GroupedRMSNormGated.apply(x, gate, weight, group_size, eps)


def warm_grouped_rms_norm_gated_kernels(
    device: torch.device,
    x_dtype: torch.dtype,
    gate_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    hidden: int,
    group_size: int,
    eps: float,
    weight_requires_grad: bool = True,
) -> None:
    """Compile forward and backward grouped gated RMSNorm kernels past the ==1 split specialization. Rank-local."""
    rows = 3 * _DWEIGHT_SPLITS
    x = torch.zeros(1, rows, hidden, device=device, dtype=x_dtype, requires_grad=True)
    gate = torch.zeros(1, rows, hidden, device=device, dtype=gate_dtype, requires_grad=True)
    weight = torch.ones(hidden, device=device, dtype=weight_dtype, requires_grad=weight_requires_grad)
    out = grouped_rms_norm_gated(x, gate, weight, group_size, eps)
    targets = (x, gate, weight) if weight_requires_grad else (x, gate)
    torch.autograd.grad(out, targets, torch.ones_like(out))
