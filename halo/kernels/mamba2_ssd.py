"""Pure-Triton Mamba-2 State Space Duality (SSD) chunk scan, forward and backward.
Keeps discretization, cumulative decay, seq_idx document isolation, and inter-chunk state
passing in FP32 SRAM while running intra- and inter-chunk contractions on Tensor Cores with
no atomics and zero giant 5D HBM intermediates."""

from __future__ import annotations

import functools
import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import cuda_device_index
from halo.kernels.triton_launch import fast_call as _fast_call
from halo.models.gradient_checkpointing import in_backward_pass

_DOT_BF16 = 0
_DOT_FP16 = 1
_DOT_TF32 = 2
_DOT_IEEE = 3
_PRECISION_TO_MODE = {"bf16": _DOT_BF16, "fp16": _DOT_FP16, "tf32": _DOT_TF32, "ieee": _DOT_IEEE}

# Per-pass CompiledKernel caches keyed on (dev_idx, dtypes, flags, dot_mode, shape_meta) for 16B-aligned calls.
# Automatically invalidated whenever a test clears kernel.device_caches.
_FWD_FAST_CACHE: dict[tuple, list] = {}
_BWD_FAST_CACHE: dict[tuple, list] = {}


@functools.cache
def _device_optin_smem(device_index: int) -> int:
    props = torch.cuda.get_device_properties(device_index)
    return int(getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block))


def _bwd_stages(device: torch.device, dot_mode: int, *, heavy: bool = False) -> int:
    """Keep 3-stage pipelining on 228 KiB datacenter GPUs (H100/B200/B300) and fit <=100 KiB GPUs (GB10/RTX)."""
    optin = _device_optin_smem(device.index if device.index is not None else torch.cuda.current_device())
    if optin >= 160 * 1024:
        return 3
    if heavy:
        return 2 if dot_mode in (_DOT_BF16, _DOT_FP16) else 1
    return 3 if dot_mode in (_DOT_BF16, _DOT_FP16) else 2


def _large_block_n(device: torch.device, dstate: int) -> int:
    """Use 128-wide state tiles on >=160 KiB datacenter GPUs (H100/H200/B200) so dstate=128 finishes in one CTA."""
    optin = _device_optin_smem(device.index if device.index is not None else torch.cuda.current_device())
    return _tile_dim(dstate, 128 if optin >= 160 * 1024 else 64)


def _native_dot_mode(dot_mode: int, *dtypes: torch.dtype) -> int:
    """Use native BF16/FP16 Tensor Cores when TF32 is requested on native BF16/FP16 operands (exact product in FP32
    accumulator, 2x Hopper WGMMA throughput, zero FP32 casts)."""
    if dot_mode == _DOT_TF32:
        if all(dt == torch.bfloat16 for dt in dtypes):
            return _DOT_BF16
        if all(dt == torch.float16 for dt in dtypes):
            return _DOT_FP16
    return dot_mode


def resolve_mamba2_dot_mode(precision: str, input_dtype: torch.dtype) -> int:
    """Resolve Tensor Core contraction mode from ``HALO_MAMBA2_PRECISION`` and input dtype."""
    mode = precision.strip().lower()
    if mode == "auto":
        if input_dtype == torch.float32:
            return _DOT_IEEE
        if input_dtype == torch.float16:
            return _DOT_FP16
        return _DOT_BF16
    if mode not in _PRECISION_TO_MODE:
        raise ValueError(f"Unsupported Mamba-2 SSD precision {precision!r} (expected auto, bf16, fp16, tf32 or ieee)")
    return _PRECISION_TO_MODE[mode]


def _tile_dim(size: int, cap: int = 64) -> int:
    return min(cap, max(16, triton.next_power_of_2(size)))


@triton.jit
def _seg_cumsum_combine(a_val, a_rst, b_val, b_rst):
    return tl.where(b_rst != 0, b_val, a_val + b_val), a_rst | b_rst


@triton.jit
def _softplus_fp32(x):
    e_neg = tl.exp(tl.minimum(x, -10.0))
    sp_neg = e_neg - 0.5 * e_neg * e_neg
    sp_mid = tl.log(1.0 + tl.exp(tl.minimum(x, 20.0)))
    return tl.where(x > 20.0, x, tl.where(x < -10.0, sp_neg, sp_mid))


@triton.jit
def _dot_fp32(a, b, DOT_MODE: tl.constexpr):
    if DOT_MODE == 0:
        return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
    if DOT_MODE == 1:
        return tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)
    if DOT_MODE == 2:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="tf32", out_dtype=tl.float32)
    return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)


@triton.jit(
    do_not_specialize=[
        "stride_dtb",
        "stride_dtl",
        "stride_seqb",
        "stride_out_b",
        "stride_out_h",
        "seqlen",
        "nchunks",
    ]
)
def _ssd_chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    dt_out_ptr,
    dA_cumsum_ptr,
    stride_dtb,
    stride_dtl,
    stride_dth,
    stride_seqb,
    stride_seql,
    stride_out_b,
    stride_out_h,
    stride_out_k,
    stride_out_q,
    seqlen,
    nchunks,
    chunk_size,
    dt_min,
    dt_max,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    ROUND_DT_IN_INPUT_DTYPE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    Q_PAD: tl.constexpr,
):
    pid_bk = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = pid_bk // nchunks
    k = pid_bk - b * nchunks

    offs_q = tl.arange(0, Q_PAD).to(tl.int64)
    t = k * chunk_size + offs_q
    in_bounds = (offs_q < chunk_size) & (t < seqlen)

    dt_raw = tl.load(dt_ptr + b * stride_dtb + t * stride_dtl + h * stride_dth, mask=in_bounds, other=0.0)
    if HAS_DT_BIAS:
        bias = tl.load(dt_bias_ptr + h).to(dt_raw.dtype)
        dt_pre = (dt_raw + bias).to(tl.float32)
    else:
        dt_pre = dt_raw.to(tl.float32)

    dt_sp = _softplus_fp32(dt_pre) if DT_SOFTPLUS else dt_pre
    if ROUND_DT_IN_INPUT_DTYPE:
        dt_sp = dt_sp.to(dt_raw.dtype).to(tl.float32)
    dt_clamped = tl.minimum(tl.maximum(dt_sp, dt_min), dt_max)
    if ROUND_DT_IN_INPUT_DTYPE:
        dt_clamped = dt_clamped.to(dt_raw.dtype).to(tl.float32)
    dt_val = tl.where(in_bounds, dt_clamped, 0.0)

    A_val = tl.load(A_ptr + h).to(tl.float32)
    dA = (dt_val * A_val).to(tl.float64)

    if HAS_SEQ_IDX:
        s_cur = tl.load(seq_idx_ptr + b * stride_seqb + t * stride_seql, mask=in_bounds, other=-2)
        t_prev = tl.maximum(t - 1, k * chunk_size)
        prev_in = (offs_q > 0) & (t_prev < seqlen) & in_bounds
        s_prev = tl.load(seq_idx_ptr + b * stride_seqb + t_prev * stride_seql, mask=prev_in, other=-3)
        reset = tl.where((offs_q == 0) | (s_cur != s_prev), 1, 0).to(tl.int32)
        dA_cs, _ = tl.associative_scan((dA, reset), axis=0, combine_fn=_seg_cumsum_combine, reverse=False)
    else:
        dA_cs = tl.cumsum(dA, axis=0)

    out_base = b * stride_out_b + h * stride_out_h + k * stride_out_k + offs_q * stride_out_q
    q_mask = offs_q < chunk_size
    tl.store(dt_out_ptr + out_base, dt_val, mask=q_mask)
    tl.store(dA_cumsum_ptr + out_base, dA_cs, mask=q_mask)


@triton.jit(do_not_specialize=["seqlen", "nchunks"])
def _ssd_cb_fwd_kernel(
    B_ptr,
    C_ptr,
    cb_group_ptr,
    stride_Bb,
    stride_Bl,
    stride_Bg,
    stride_Bn,
    stride_Cb,
    stride_Cl,
    stride_Cg,
    stride_Cn,
    stride_cb_b,
    stride_cb_k,
    stride_cb_g,
    stride_cb_q,
    stride_cb_s,
    seqlen,
    nchunks,
    chunk_size,
    dstate,
    DOT_MODE: tl.constexpr,
    SINGLE_N: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_tile = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    pid_bk = tl.program_id(2).to(tl.int64)

    b = pid_bk // nchunks
    k = pid_bk - b * nchunks

    # Exact lower-triangular tile decode: 0 <= pid_s <= pid_q.
    pid_q = ((tl.sqrt((8 * pid_tile + 1).to(tl.float64)) - 1.0) * 0.5).to(tl.int64)
    pid_q = tl.where((pid_q + 1) * (pid_q + 2) // 2 <= pid_tile, pid_q + 1, pid_q)
    pid_q = tl.where(pid_q * (pid_q + 1) // 2 > pid_tile, pid_q - 1, pid_q)
    pid_s = pid_tile - pid_q * (pid_q + 1) // 2

    chunk_start = k * chunk_size
    chunk_len = tl.minimum(chunk_size, seqlen - chunk_start)
    if pid_q * BLOCK_Q >= chunk_len:
        return
    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    q_mask = offs_q < chunk_len
    s_mask = offs_s < chunk_len
    t_q = chunk_start + offs_q
    t_s = chunk_start + offs_s

    if SINGLE_N:
        offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = offs_n < dstate
        C_ptrs = C_ptr + b * stride_Cb + t_q[:, None] * stride_Cl + g * stride_Cg + offs_n[None, :] * stride_Cn
        B_ptrs = B_ptr + b * stride_Bb + t_s[None, :] * stride_Bl + g * stride_Bg + offs_n[:, None] * stride_Bn
        C_tile = tl.load(C_ptrs, mask=q_mask[:, None] & n_mask[None, :], other=0.0)
        B_tile = tl.load(B_ptrs, mask=n_mask[:, None] & s_mask[None, :], other=0.0)
        cb = _dot_fp32(C_tile, B_tile, DOT_MODE)
    else:
        cb = tl.zeros((BLOCK_Q, BLOCK_S), dtype=tl.float32)
        for n_start in range(0, dstate, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = offs_n < dstate
            C_ptrs = C_ptr + b * stride_Cb + t_q[:, None] * stride_Cl + g * stride_Cg + offs_n[None, :] * stride_Cn
            B_ptrs = B_ptr + b * stride_Bb + t_s[None, :] * stride_Bl + g * stride_Bg + offs_n[:, None] * stride_Bn
            C_tile = tl.load(C_ptrs, mask=q_mask[:, None] & n_mask[None, :], other=0.0)
            B_tile = tl.load(B_ptrs, mask=n_mask[:, None] & s_mask[None, :], other=0.0)
            cb += _dot_fp32(C_tile, B_tile, DOT_MODE)

    out_ptrs = (
        cb_group_ptr
        + b * stride_cb_b
        + k * stride_cb_k
        + g * stride_cb_g
        + offs_q[:, None] * stride_cb_q
        + offs_s[None, :] * stride_cb_s
    )
    tl.store(out_ptrs, cb, mask=q_mask[:, None] & s_mask[None, :])


@triton.jit(do_not_specialize=["stride_dth", "stride_seqb", "seqlen", "nchunks"])
def _ssd_chunk_state_fwd_kernel(
    x_ptr,
    B_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    states_ptr,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_Bb,
    stride_Bl,
    stride_Bg,
    stride_Bn,
    stride_dtb,
    stride_dth,
    stride_dtk,
    stride_dtq,
    stride_seqb,
    stride_seql,
    stride_sb,
    stride_sk,
    stride_sh,
    stride_sp,
    stride_sn,
    seqlen,
    nchunks,
    chunk_size,
    headdim,
    dstate,
    heads_per_group,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_MODE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    pid_pn = tl.program_id(1).to(tl.int64)
    pid_bk = tl.program_id(2).to(tl.int64)

    b = pid_bk // nchunks
    k = pid_bk - b * nchunks
    g = h // heads_per_group
    num_n = tl.cdiv(dstate, BLOCK_N)
    pid_p = pid_pn // num_n
    pid_n = pid_pn - pid_p * num_n

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    p_mask = offs_p < headdim
    n_mask = offs_n < dstate

    chunk_start = k * chunk_size
    chunk_len = tl.minimum(chunk_size, seqlen - chunk_start)
    last_l = chunk_len - 1

    dt_base = b * stride_dtb + h * stride_dth + k * stride_dtk
    dA_end = tl.load(dA_cumsum_ptr + dt_base + last_l * stride_dtq)
    seq_end = tl.load(seq_idx_ptr + b * stride_seqb + (chunk_start + last_l) * stride_seql) if HAS_SEQ_IDX else 0

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for l_start in range(0, chunk_len, BLOCK_K):
        offs_l = l_start + tl.arange(0, BLOCK_K).to(tl.int64)
        l_mask = offs_l < chunk_len
        t = chunk_start + offs_l

        dt_l = tl.load(dt_ptr + dt_base + offs_l * stride_dtq, mask=l_mask, other=0.0)
        dA_l = tl.load(dA_cumsum_ptr + dt_base + offs_l * stride_dtq, mask=l_mask, other=0.0)
        if HAS_SEQ_IDX:
            s_l = tl.load(seq_idx_ptr + b * stride_seqb + t * stride_seql, mask=l_mask, other=-2)
            valid_l = l_mask & (s_l == seq_end)
        else:
            valid_l = l_mask
        scale = tl.where(valid_l, dt_l * tl.exp(tl.minimum((dA_end - dA_l).to(tl.float32), 0.0)), 0.0)

        x_ptrs = x_ptr + b * stride_xb + t[None, :] * stride_xl + h * stride_xh + offs_p[:, None] * stride_xp
        x_tile = tl.load(x_ptrs, mask=p_mask[:, None] & valid_l[None, :], other=0.0).to(tl.float32)
        x_scaled = x_tile * scale[None, :]

        B_ptrs = B_ptr + b * stride_Bb + t[:, None] * stride_Bl + g * stride_Bg + offs_n[None, :] * stride_Bn
        B_tile = tl.load(B_ptrs, mask=valid_l[:, None] & n_mask[None, :], other=0.0)
        acc += _dot_fp32(x_scaled, B_tile, DOT_MODE)

    s_ptrs = (
        states_ptr
        + b * stride_sb
        + k * stride_sk
        + h * stride_sh
        + offs_p[:, None] * stride_sp
        + offs_n[None, :] * stride_sn
    )
    tl.store(s_ptrs, acc, mask=p_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["stride_dah", "stride_seqb", "seqlen", "nchunks"])
def _ssd_state_passing_fwd_kernel(
    chunk_states_ptr,
    dA_cumsum_ptr,
    initial_states_ptr,
    seq_idx_ptr,
    states_in_ptr,
    final_states_ptr,
    stride_cb,
    stride_ck,
    stride_ch,
    stride_cpn,
    stride_dab,
    stride_dah,
    stride_dak,
    stride_daq,
    stride_ib,
    stride_ih,
    stride_ipn,
    stride_seqb,
    stride_seql,
    stride_ob,
    stride_ok,
    stride_oh,
    stride_opn,
    stride_fb,
    stride_fh,
    stride_fpn,
    seqlen,
    nchunks,
    chunk_size,
    dim_pn,
    HAS_INIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_PN: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pid_pn = tl.program_id(2).to(tl.int64)

    offs_pn = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN).to(tl.int64)
    pn_mask = offs_pn < dim_pn

    if HAS_INIT:
        state = tl.load(
            initial_states_ptr + b * stride_ib + h * stride_ih + offs_pn * stride_ipn, mask=pn_mask, other=0.0
        ).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_PN,), dtype=tl.float32)

    dA_base = b * stride_dab + h * stride_dah
    for k in range(0, nchunks):
        chunk_start = k * chunk_size
        last_l = tl.minimum(chunk_size, seqlen - chunk_start) - 1
        s_start = 0
        if HAS_SEQ_IDX:
            s_start = tl.load(seq_idx_ptr + b * stride_seqb + chunk_start * stride_seql)
            if k > 0:
                s_prev_end = tl.load(seq_idx_ptr + b * stride_seqb + (chunk_start - 1) * stride_seql)
                state = tl.where(s_start == s_prev_end, state, 0.0)
        tl.store(
            states_in_ptr + b * stride_ob + k * stride_ok + h * stride_oh + offs_pn * stride_opn,
            state.to(states_in_ptr.dtype.element_ty),
            mask=pn_mask,
        )

        dA_last = tl.load(dA_cumsum_ptr + dA_base + k * stride_dak + last_l * stride_daq).to(tl.float32)
        scale = tl.exp(dA_last)
        if HAS_SEQ_IDX:
            s_end = tl.load(seq_idx_ptr + b * stride_seqb + (chunk_start + last_l) * stride_seql)
            scale = tl.where(s_start == s_end, scale, 0.0)

        cs = tl.load(
            chunk_states_ptr + b * stride_cb + k * stride_ck + h * stride_ch + offs_pn * stride_cpn,
            mask=pn_mask,
            other=0.0,
        )
        state = scale * state + cs

    tl.store(final_states_ptr + b * stride_fb + h * stride_fh + offs_pn * stride_fpn, state, mask=pn_mask)


@triton.jit(do_not_specialize=["stride_dth", "stride_seqb", "seqlen", "nchunks"])
def _ssd_chunk_scan_fwd_kernel(
    x_ptr,
    C_ptr,
    cb_group_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    states_in_ptr,
    D_ptr,
    seq_idx_ptr,
    out_ptr,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_Cb,
    stride_Cl,
    stride_Cg,
    stride_Cn,
    stride_cb_b,
    stride_cb_k,
    stride_cb_g,
    stride_cb_q,
    stride_cb_s,
    stride_dtb,
    stride_dth,
    stride_dtk,
    stride_dtq,
    stride_sb,
    stride_sk,
    stride_sh,
    stride_sp,
    stride_sn,
    stride_seqb,
    stride_seql,
    stride_ob,
    stride_ol,
    stride_oh,
    stride_op,
    seqlen,
    nchunks,
    chunk_size,
    headdim,
    dstate,
    heads_per_group,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_MODE: tl.constexpr,
    H_TILE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_h = tl.program_id(0).to(tl.int64)
    pid_mp = tl.program_id(1).to(tl.int64)
    pid_bk = tl.program_id(2).to(tl.int64)

    b = pid_bk // nchunks
    k = pid_bk - b * nchunks
    h0 = pid_h * H_TILE
    h1 = h0 + 1
    g = h0 // heads_per_group
    num_p = tl.cdiv(headdim, BLOCK_P)
    pid_m = pid_mp // num_p
    pid_p = pid_mp - pid_m * num_p

    chunk_start = k * chunk_size
    chunk_len = tl.minimum(chunk_size, seqlen - chunk_start)
    if pid_m * BLOCK_M >= chunk_len:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    m_mask = offs_m < chunk_len
    p_mask = offs_p < headdim
    t_m = chunk_start + offs_m

    dt_base0 = b * stride_dtb + h0 * stride_dth + k * stride_dtk
    dA_m0 = tl.load(dA_cumsum_ptr + dt_base0 + offs_m * stride_dtq, mask=m_mask, other=0.0)
    if H_TILE == 2:
        dt_base1 = dt_base0 + stride_dth
        dA_m1 = tl.load(dA_cumsum_ptr + dt_base1 + offs_m * stride_dtq, mask=m_mask, other=0.0)

    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + b * stride_seqb + t_m * stride_seql, mask=m_mask, other=-2)
        seq_chunk_start = tl.load(seq_idx_ptr + b * stride_seqb + chunk_start * stride_seql)
        off_valid = m_mask & (seq_m == seq_chunk_start)
    else:
        seq_m = tl.zeros((BLOCK_M,), dtype=tl.int32)
        off_valid = m_mask

    # Off-diagonal contribution from incoming chunk state, reusing group-shared C across H_TILE heads.
    acc0 = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
    s_base0 = states_in_ptr + b * stride_sb + k * stride_sk + h0 * stride_sh
    if H_TILE == 2:
        acc1 = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
        s_base1 = s_base0 + stride_sh
    for n_start in range(0, dstate, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = offs_n < dstate
        C_ptrs = C_ptr + b * stride_Cb + t_m[:, None] * stride_Cl + g * stride_Cg + offs_n[None, :] * stride_Cn
        C_tile = tl.load(C_ptrs, mask=off_valid[:, None] & n_mask[None, :], other=0.0)
        S_ptrs0 = s_base0 + offs_p[None, :] * stride_sp + offs_n[:, None] * stride_sn
        S_tile0 = tl.load(S_ptrs0, mask=n_mask[:, None] & p_mask[None, :], other=0.0)
        acc0 += _dot_fp32(C_tile, S_tile0, DOT_MODE)
        if H_TILE == 2:
            S_ptrs1 = s_base1 + offs_p[None, :] * stride_sp + offs_n[:, None] * stride_sn
            S_tile1 = tl.load(S_ptrs1, mask=n_mask[:, None] & p_mask[None, :], other=0.0)
            acc1 += _dot_fp32(C_tile, S_tile1, DOT_MODE)

    acc0 = acc0 * tl.where(off_valid, tl.exp(dA_m0.to(tl.float32)), 0.0)[:, None]
    d_val0 = tl.load(D_ptr + h0).to(tl.float32) if HAS_D else 0.0
    if H_TILE == 2:
        acc1 = acc1 * tl.where(off_valid, tl.exp(dA_m1.to(tl.float32)), 0.0)[:, None]
        d_val1 = tl.load(D_ptr + h1).to(tl.float32) if HAS_D else 0.0

    # Intra-chunk causal lower-triangular blocks reading precomputed group-shared cb_group from L2.
    cb_base = cb_group_ptr + b * stride_cb_b + k * stride_cb_k + g * stride_cb_g
    s_limit = tl.minimum(chunk_len, (pid_m + 1) * BLOCK_M)
    for s_start in range(0, s_limit, BLOCK_S):
        offs_s = s_start + tl.arange(0, BLOCK_S).to(tl.int64)
        s_mask = offs_s < chunk_len
        t_s = chunk_start + offs_s

        cb = tl.load(
            cb_base + offs_m[:, None] * stride_cb_q + offs_s[None, :] * stride_cb_s,
            mask=m_mask[:, None] & s_mask[None, :],
            other=0.0,
        )
        valid = (offs_m[:, None] >= offs_s[None, :]) & m_mask[:, None] & s_mask[None, :]
        if HAS_SEQ_IDX:
            seq_s = tl.load(seq_idx_ptr + b * stride_seqb + t_s * stride_seql, mask=s_mask, other=-3)
            valid = valid & (seq_m[:, None] == seq_s[None, :])

        dA_s0 = tl.load(dA_cumsum_ptr + dt_base0 + offs_s * stride_dtq, mask=s_mask, other=0.0)
        dt_s0 = tl.load(dt_ptr + dt_base0 + offs_s * stride_dtq, mask=s_mask, other=0.0)
        decay0 = tl.where(valid, tl.exp(tl.minimum((dA_m0[:, None] - dA_s0[None, :]).to(tl.float32), 0.0)), 0.0)
        weights0 = cb * decay0 * dt_s0[None, :]
        x_ptrs0 = x_ptr + b * stride_xb + t_s[:, None] * stride_xl + h0 * stride_xh + offs_p[None, :] * stride_xp
        x_tile0 = tl.load(x_ptrs0, mask=s_mask[:, None] & p_mask[None, :], other=0.0)
        acc0 += _dot_fp32(weights0, x_tile0, DOT_MODE)
        if HAS_D and (BLOCK_S == BLOCK_M):
            is_diag0 = s_start == pid_m * BLOCK_M
            if is_diag0:
                acc0 += d_val0 * x_tile0.to(tl.float32)

        if H_TILE == 2:
            dA_s1 = tl.load(dA_cumsum_ptr + dt_base1 + offs_s * stride_dtq, mask=s_mask, other=0.0)
            dt_s1 = tl.load(dt_ptr + dt_base1 + offs_s * stride_dtq, mask=s_mask, other=0.0)
            decay1 = tl.where(valid, tl.exp(tl.minimum((dA_m1[:, None] - dA_s1[None, :]).to(tl.float32), 0.0)), 0.0)
            weights1 = cb * decay1 * dt_s1[None, :]
            x_tile1 = tl.load(x_ptrs0 + stride_xh, mask=s_mask[:, None] & p_mask[None, :], other=0.0)
            acc1 += _dot_fp32(weights1, x_tile1, DOT_MODE)
            if HAS_D and (BLOCK_S == BLOCK_M):
                is_diag1 = s_start == pid_m * BLOCK_M
                if is_diag1:
                    acc1 += d_val1 * x_tile1.to(tl.float32)

    if HAS_D and (BLOCK_S != BLOCK_M):
        x_m_ptrs0 = x_ptr + b * stride_xb + t_m[:, None] * stride_xl + h0 * stride_xh + offs_p[None, :] * stride_xp
        x_m0 = tl.load(x_m_ptrs0, mask=m_mask[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
        acc0 += d_val0 * x_m0
        if H_TILE == 2:
            x_m1 = tl.load(x_m_ptrs0 + stride_xh, mask=m_mask[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
            acc1 += d_val1 * x_m1

    o_ptrs0 = out_ptr + b * stride_ob + t_m[:, None] * stride_ol + h0 * stride_oh + offs_p[None, :] * stride_op
    tl.store(o_ptrs0, acc0, mask=m_mask[:, None] & p_mask[None, :])
    if H_TILE == 2:
        tl.store(o_ptrs0 + stride_oh, acc1, mask=m_mask[:, None] & p_mask[None, :])


@triton.jit(do_not_specialize=["stride_dah", "stride_seqb", "seqlen", "nchunks"])
def _ssd_bwd_dstates_kernel(
    dout_ptr,
    C_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    dstates_ptr,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_dop,
    stride_Cb,
    stride_Cl,
    stride_Cg,
    stride_Cn,
    stride_dab,
    stride_dah,
    stride_dak,
    stride_daq,
    stride_seqb,
    stride_seql,
    stride_dsb,
    stride_dsk,
    stride_dsh,
    stride_dsp,
    stride_dsn,
    seqlen,
    nchunks,
    chunk_size,
    headdim,
    dstate,
    heads_per_group,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_MODE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    pid_pn = tl.program_id(1).to(tl.int64)
    pid_bk = tl.program_id(2).to(tl.int64)

    b = pid_bk // nchunks
    k = pid_bk - b * nchunks
    g = h // heads_per_group
    num_n = tl.cdiv(dstate, BLOCK_N)
    pid_p = pid_pn // num_n
    pid_n = pid_pn - pid_p * num_n

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    p_mask = offs_p < headdim
    n_mask = offs_n < dstate

    chunk_start = k * chunk_size
    chunk_len = tl.minimum(chunk_size, seqlen - chunk_start)
    dA_base = b * stride_dab + h * stride_dah + k * stride_dak
    seq_chunk_start = tl.load(seq_idx_ptr + b * stride_seqb + chunk_start * stride_seql) if HAS_SEQ_IDX else 0

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for l_start in range(0, chunk_len, BLOCK_K):
        offs_l = l_start + tl.arange(0, BLOCK_K).to(tl.int64)
        l_mask = offs_l < chunk_len
        t = chunk_start + offs_l

        dA_l = tl.load(dA_cumsum_ptr + dA_base + offs_l * stride_daq, mask=l_mask, other=0.0)
        if HAS_SEQ_IDX:
            s_l = tl.load(seq_idx_ptr + b * stride_seqb + t * stride_seql, mask=l_mask, other=-2)
            valid_l = l_mask & (s_l == seq_chunk_start)
        else:
            valid_l = l_mask
        scale = tl.where(valid_l, tl.exp(dA_l.to(tl.float32)), 0.0)

        do_ptrs = dout_ptr + b * stride_dob + t[None, :] * stride_dol + h * stride_doh + offs_p[:, None] * stride_dop
        do_tile = tl.load(do_ptrs, mask=p_mask[:, None] & valid_l[None, :], other=0.0).to(tl.float32) * scale[None, :]

        C_ptrs = C_ptr + b * stride_Cb + t[:, None] * stride_Cl + g * stride_Cg + offs_n[None, :] * stride_Cn
        C_tile = tl.load(C_ptrs, mask=valid_l[:, None] & n_mask[None, :], other=0.0)
        acc += _dot_fp32(do_tile, C_tile, DOT_MODE)

    ds_ptrs = (
        dstates_ptr
        + b * stride_dsb
        + k * stride_dsk
        + h * stride_dsh
        + offs_p[:, None] * stride_dsp
        + offs_n[None, :] * stride_dsn
    )
    tl.store(ds_ptrs, acc, mask=p_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["stride_dah", "stride_seqb", "stride_dpb", "stride_dph", "seqlen", "nchunks"])
def _ssd_state_passing_bwd_kernel(
    states_in_ptr,
    dstates_in_ptr,
    dA_cumsum_ptr,
    dfinal_states_ptr,
    seq_idx_ptr,
    dchunk_states_ptr,
    ddA_pass_partial_ptr,
    dinitial_states_ptr,
    stride_sb,
    stride_sk,
    stride_sh,
    stride_spn,
    stride_dsb,
    stride_dsk,
    stride_dsh,
    stride_dspn,
    stride_dab,
    stride_dah,
    stride_dak,
    stride_daq,
    stride_dfb,
    stride_dfh,
    stride_dfpn,
    stride_seqb,
    stride_seql,
    stride_dcb,
    stride_dck,
    stride_dch,
    stride_dcpn,
    stride_dpb,
    stride_dph,
    stride_dpk,
    stride_dpt,
    stride_dib,
    stride_dih,
    stride_dipn,
    seqlen,
    nchunks,
    chunk_size,
    dim_pn,
    HAS_DFINAL: tl.constexpr,
    HAS_DINIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_PN: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pid_pn = tl.program_id(2).to(tl.int64)

    offs_pn = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN).to(tl.int64)
    pn_mask = offs_pn < dim_pn

    if HAS_DFINAL:
        dstate = tl.load(
            dfinal_states_ptr + b * stride_dfb + h * stride_dfh + offs_pn * stride_dfpn, mask=pn_mask, other=0.0
        ).to(tl.float32)
    else:
        dstate = tl.zeros((BLOCK_PN,), dtype=tl.float32)

    dA_base = b * stride_dab + h * stride_dah
    for rev_i in range(0, nchunks):
        k = nchunks - 1 - rev_i
        chunk_start = k * chunk_size
        last_l = tl.minimum(chunk_size, seqlen - chunk_start) - 1

        tl.store(
            dchunk_states_ptr + b * stride_dcb + k * stride_dck + h * stride_dch + offs_pn * stride_dcpn,
            dstate.to(dchunk_states_ptr.dtype.element_ty),
            mask=pn_mask,
        )

        dA_last = tl.load(dA_cumsum_ptr + dA_base + k * stride_dak + last_l * stride_daq).to(tl.float32)
        scale = tl.exp(dA_last)
        s_start = 0
        if HAS_SEQ_IDX:
            s_start = tl.load(seq_idx_ptr + b * stride_seqb + chunk_start * stride_seql)
            s_end = tl.load(seq_idx_ptr + b * stride_seqb + (chunk_start + last_l) * stride_seql)
            scale = tl.where(s_start == s_end, scale, 0.0)

        s_in = tl.load(
            states_in_ptr + b * stride_sb + k * stride_sk + h * stride_sh + offs_pn * stride_spn,
            mask=pn_mask,
            other=0.0,
        )
        ddA_tile = tl.sum(dstate * scale * s_in, axis=0)
        tl.store(
            ddA_pass_partial_ptr + b * stride_dpb + h * stride_dph + k * stride_dpk + pid_pn * stride_dpt,
            ddA_tile,
        )

        ds_in = tl.load(
            dstates_in_ptr + b * stride_dsb + k * stride_dsk + h * stride_dsh + offs_pn * stride_dspn,
            mask=pn_mask,
            other=0.0,
        )
        dstate_prev = scale * dstate + ds_in
        if k > 0:
            if HAS_SEQ_IDX:
                s_prev_end = tl.load(seq_idx_ptr + b * stride_seqb + (chunk_start - 1) * stride_seql)
                dstate = tl.where(s_start == s_prev_end, dstate_prev, 0.0)
            else:
                dstate = dstate_prev
        else:
            dstate = dstate_prev

    if HAS_DINIT:
        tl.store(
            dinitial_states_ptr + b * stride_dib + h * stride_dih + offs_pn * stride_dipn,
            dstate,
            mask=pn_mask,
        )


@triton.jit(
    do_not_specialize=["stride_dth", "stride_seqb", "stride_epb", "stride_eph", "stride_dDb", "seqlen", "nchunks"]
)
def _ssd_bwd_dx_ddt_dA_dD_kernel(
    x_ptr,
    dout_ptr,
    B_ptr,
    cb_group_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    dchunk_states_ptr,
    D_ptr,
    seq_idx_ptr,
    dx_ptr,
    ddt_x_ptr,
    ddA_cs_neg_ptr,
    ddA_end_partial_ptr,
    dD_partial_ptr,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_dop,
    stride_Bb,
    stride_Bl,
    stride_Bg,
    stride_Bn,
    stride_cb_b,
    stride_cb_k,
    stride_cb_g,
    stride_cb_q,
    stride_cb_s,
    stride_dtb,
    stride_dth,
    stride_dtk,
    stride_dtq,
    stride_dcb,
    stride_dck,
    stride_dch,
    stride_dcp,
    stride_dcn,
    stride_seqb,
    stride_seql,
    stride_dxb,
    stride_dxl,
    stride_dxh,
    stride_dxp,
    stride_epb,
    stride_eph,
    stride_epk,
    stride_ept,
    stride_dDb,
    stride_dDk,
    stride_dDh,
    stride_dDt,
    seqlen,
    nchunks,
    chunk_size,
    headdim,
    dstate,
    heads_per_group,
    HAS_D: tl.constexpr,
    COMPUTE_DD: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_MODE: tl.constexpr,
    SINGLE_P: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    pid_bk = tl.program_id(2).to(tl.int64)

    b = pid_bk // nchunks
    k = pid_bk - b * nchunks
    g = h // heads_per_group

    chunk_start = k * chunk_size
    chunk_len = tl.minimum(chunk_size, seqlen - chunk_start)
    if pid_s * BLOCK_S >= chunk_len:
        tl.store(ddA_end_partial_ptr + b * stride_epb + h * stride_eph + k * stride_epk + pid_s * stride_ept, 0.0)
        if COMPUTE_DD:
            tl.store(dD_partial_ptr + b * stride_dDb + k * stride_dDk + h * stride_dDh + pid_s * stride_dDt, 0.0)
        return
    last_l = chunk_len - 1
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    s_mask = offs_s < chunk_len
    t_s = chunk_start + offs_s

    dt_base = b * stride_dtb + h * stride_dth + k * stride_dtk
    dt_s = tl.load(dt_ptr + dt_base + offs_s * stride_dtq, mask=s_mask, other=0.0)
    dA_s = tl.load(dA_cumsum_ptr + dt_base + offs_s * stride_dtq, mask=s_mask, other=0.0)
    dA_end = tl.load(dA_cumsum_ptr + dt_base + last_l * stride_dtq)

    if HAS_SEQ_IDX:
        seq_s = tl.load(seq_idx_ptr + b * stride_seqb + t_s * stride_seql, mask=s_mask, other=-2)
        seq_end = tl.load(seq_idx_ptr + b * stride_seqb + (chunk_start + last_l) * stride_seql)
        cs_valid = s_mask & (seq_s == seq_end)
    else:
        seq_s = tl.zeros((BLOCK_S,), dtype=tl.int32)
        cs_valid = s_mask
    # Only s < last_l depends on dA_end - dA_s (at s == last_l the exponent is identically 0).
    cs_strict = cs_valid & (offs_s < last_l)
    scale_end = tl.where(cs_valid, tl.exp(tl.minimum((dA_end - dA_s).to(tl.float32), 0.0)), 0.0)
    d_val = tl.load(D_ptr + h).to(tl.float32) if HAS_D else 0.0
    ddt_acc = tl.zeros((BLOCK_S,), dtype=tl.float32)
    inner_cs_acc = tl.zeros((BLOCK_S,), dtype=tl.float32)
    dD_acc = 0.0
    dcs_base = dchunk_states_ptr + b * stride_dcb + k * stride_dck + h * stride_dch
    cb_base = cb_group_ptr + b * stride_cb_b + k * stride_cb_k + g * stride_cb_g

    l_begin = pid_s * BLOCK_S
    p_iters = 1 if SINGLE_P else tl.cdiv(headdim, BLOCK_P)
    for p_idx in range(0, p_iters):
        p_start = 0 if SINGLE_P else p_idx * BLOCK_P
        offs_p = p_start + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = offs_p < headdim

        # Intra-chunk upper-triangular backward (l >= s) reading precomputed group-shared cb_group^T from L2.
        dx_diag = tl.zeros((BLOCK_S, BLOCK_P), dtype=tl.float32)
        for l_start in range(l_begin, chunk_len, BLOCK_L):
            offs_l = l_start + tl.arange(0, BLOCK_L).to(tl.int64)
            l_mask = offs_l < chunk_len
            t_l = chunk_start + offs_l

            cb_t = tl.load(
                cb_base + offs_l[None, :] * stride_cb_q + offs_s[:, None] * stride_cb_s,
                mask=s_mask[:, None] & l_mask[None, :],
                other=0.0,
            )
            valid = (offs_l[None, :] >= offs_s[:, None]) & s_mask[:, None] & l_mask[None, :]
            if HAS_SEQ_IDX:
                seq_l = tl.load(seq_idx_ptr + b * stride_seqb + t_l * stride_seql, mask=l_mask, other=-3)
                valid = valid & (seq_l[None, :] == seq_s[:, None])

            dA_l = tl.load(dA_cumsum_ptr + dt_base + offs_l * stride_dtq, mask=l_mask, other=0.0)
            decay_t = tl.where(valid, tl.exp(tl.minimum((dA_l[None, :] - dA_s[:, None]).to(tl.float32), 0.0)), 0.0)
            w_t = cb_t * decay_t
            do_l_ptrs = (
                dout_ptr + b * stride_dob + t_l[:, None] * stride_dol + h * stride_doh + offs_p[None, :] * stride_dop
            )
            do_l = tl.load(do_l_ptrs, mask=l_mask[:, None] & p_mask[None, :], other=0.0)
            dx_diag += _dot_fp32(w_t, do_l, DOT_MODE)

        # Chunk-state backward + single x_s load + optional skip D + store dx.
        dx_cs = tl.zeros((BLOCK_S, BLOCK_P), dtype=tl.float32)
        for n_start in range(0, dstate, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = offs_n < dstate
            B_ptrs = B_ptr + b * stride_Bb + t_s[:, None] * stride_Bl + g * stride_Bg + offs_n[None, :] * stride_Bn
            B_tile = tl.load(B_ptrs, mask=cs_valid[:, None] & n_mask[None, :], other=0.0)
            DCS_ptrs = dcs_base + offs_p[None, :] * stride_dcp + offs_n[:, None] * stride_dcn
            DCS_tile = tl.load(DCS_ptrs, mask=n_mask[:, None] & p_mask[None, :], other=0.0)
            dx_cs += _dot_fp32(B_tile, DCS_tile, DOT_MODE)
        dx_cs = dx_cs * scale_end[:, None]

        x_s_ptrs = x_ptr + b * stride_xb + t_s[:, None] * stride_xl + h * stride_xh + offs_p[None, :] * stride_xp
        x_s = tl.load(x_s_ptrs, mask=s_mask[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
        inner_cs_acc += tl.sum(dx_cs * x_s, axis=1) * dt_s
        dx_scaled = dx_diag + dx_cs
        ddt_acc += tl.sum(dx_scaled * x_s, axis=1)
        dx_total = dx_scaled * dt_s[:, None]
        if HAS_D:
            do_s_ptrs = (
                dout_ptr + b * stride_dob + t_s[:, None] * stride_dol + h * stride_doh + offs_p[None, :] * stride_dop
            )
            do_s = tl.load(do_s_ptrs, mask=s_mask[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
            dx_total += d_val * do_s
            if COMPUTE_DD:
                dD_acc += tl.sum(do_s * x_s)
        dx_ptrs = dx_ptr + b * stride_dxb + t_s[:, None] * stride_dxl + h * stride_dxh + offs_p[None, :] * stride_dxp
        tl.store(dx_ptrs, dx_total.to(dx_ptr.dtype.element_ty), mask=s_mask[:, None] & p_mask[None, :])

    q_mask = offs_s < chunk_size
    inner_cs = tl.where(cs_strict, inner_cs_acc, 0.0)
    tl.store(ddt_x_ptr + dt_base + offs_s * stride_dtq, tl.where(s_mask, ddt_acc, 0.0), mask=q_mask)
    tl.store(ddA_cs_neg_ptr + dt_base + offs_s * stride_dtq, -inner_cs, mask=q_mask)
    tl.store(
        ddA_end_partial_ptr + b * stride_epb + h * stride_eph + k * stride_epk + pid_s * stride_ept,
        tl.sum(inner_cs, axis=0),
    )
    if COMPUTE_DD:
        tl.store(
            dD_partial_ptr + b * stride_dDb + k * stride_dDk + h * stride_dDh + pid_s * stride_dDt,
            dD_acc,
        )


@triton.jit(do_not_specialize=["stride_dth", "stride_seqb", "stride_drh", "seqlen", "nchunks"])
def _ssd_bwd_dcb_group_kernel(
    x_ptr,
    dout_ptr,
    cb_group_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    dcb_group_ptr,
    ddA_row_partial_ptr,
    ddA_col_partial_ptr,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_dop,
    stride_cb_b,
    stride_cb_k,
    stride_cb_g,
    stride_cb_q,
    stride_cb_s,
    stride_dtb,
    stride_dth,
    stride_dtk,
    stride_dtq,
    stride_seqb,
    stride_seql,
    stride_dcb_b,
    stride_dcb_k,
    stride_dcb_g,
    stride_dcb_q,
    stride_dcb_s,
    stride_drb,
    stride_drh,
    stride_drk,
    stride_drt,
    stride_drq,
    seqlen,
    nchunks,
    chunk_size,
    headdim,
    heads_per_group,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_MODE: tl.constexpr,
    SINGLE_P: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_tile = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    pid_bk = tl.program_id(2).to(tl.int64)

    b = pid_bk // nchunks
    k = pid_bk - b * nchunks

    # Exact lower-triangular tile decode: 0 <= pid_s <= pid_q.
    pid_q = ((tl.sqrt((8 * pid_tile + 1).to(tl.float64)) - 1.0) * 0.5).to(tl.int64)
    pid_q = tl.where((pid_q + 1) * (pid_q + 2) // 2 <= pid_tile, pid_q + 1, pid_q)
    pid_q = tl.where(pid_q * (pid_q + 1) // 2 > pid_tile, pid_q - 1, pid_q)
    pid_s = pid_tile - pid_q * (pid_q + 1) // 2

    chunk_start = k * chunk_size
    chunk_len = tl.minimum(chunk_size, seqlen - chunk_start)
    if pid_q * BLOCK_Q >= chunk_len:
        return
    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    q_mask = offs_q < chunk_len
    s_mask = offs_s < chunk_len
    t_q = chunk_start + offs_q
    t_s = chunk_start + offs_s

    valid_c = (offs_q[:, None] >= offs_s[None, :]) & q_mask[:, None] & s_mask[None, :]
    if HAS_SEQ_IDX:
        seq_q = tl.load(seq_idx_ptr + b * stride_seqb + t_q * stride_seql, mask=q_mask, other=-2)
        seq_s = tl.load(seq_idx_ptr + b * stride_seqb + t_s * stride_seql, mask=s_mask, other=-3)
        valid_c = valid_c & (seq_q[:, None] == seq_s[None, :])
    strict_valid = valid_c & (offs_q[:, None] > offs_s[None, :])

    # Read precomputed group-shared C[q] @ B[s]^T from L2 for strictly lower-triangular cancellation-free ddA_cs.
    cb_qs = tl.load(
        cb_group_ptr
        + b * stride_cb_b
        + k * stride_cb_k
        + g * stride_cb_g
        + offs_q[:, None] * stride_cb_q
        + offs_s[None, :] * stride_cb_s,
        mask=q_mask[:, None] & s_mask[None, :],
        other=0.0,
    )

    dcb_acc = tl.zeros((BLOCK_Q, BLOCK_S), dtype=tl.float32)
    h_start = g * heads_per_group
    p_iters = 1 if SINGLE_P else tl.cdiv(headdim, BLOCK_P)
    q_store = offs_q < chunk_size
    s_store = offs_s < chunk_size
    for h_off in range(0, heads_per_group):
        h = h_start + h_off
        dt_base = b * stride_dtb + h * stride_dth + k * stride_dtk
        dA_q = tl.load(dA_cumsum_ptr + dt_base + offs_q * stride_dtq, mask=q_mask, other=0.0)
        dA_s = tl.load(dA_cumsum_ptr + dt_base + offs_s * stride_dtq, mask=s_mask, other=0.0)
        dt_s = tl.load(dt_ptr + dt_base + offs_s * stride_dtq, mask=s_mask, other=0.0)

        dout_x = tl.zeros((BLOCK_Q, BLOCK_S), dtype=tl.float32)
        for p_idx in range(0, p_iters):
            p_start = 0 if SINGLE_P else p_idx * BLOCK_P
            offs_p = p_start + tl.arange(0, BLOCK_P).to(tl.int64)
            p_mask = offs_p < headdim
            do_q_ptrs = (
                dout_ptr + b * stride_dob + t_q[:, None] * stride_dol + h * stride_doh + offs_p[None, :] * stride_dop
            )
            x_s_ptrs = x_ptr + b * stride_xb + t_s[None, :] * stride_xl + h * stride_xh + offs_p[:, None] * stride_xp
            do_tile = tl.load(do_q_ptrs, mask=q_mask[:, None] & p_mask[None, :], other=0.0)
            x_tile = tl.load(x_s_ptrs, mask=p_mask[:, None] & s_mask[None, :], other=0.0)
            dout_x += _dot_fp32(do_tile, x_tile, DOT_MODE)

        dcb_h = (
            dout_x
            * tl.where(valid_c, tl.exp(tl.minimum((dA_q[:, None] - dA_s[None, :]).to(tl.float32), 0.0)), 0.0)
            * dt_s[None, :]
        )
        dcb_acc += dcb_h

        P_h = tl.where(strict_valid, dcb_h * cb_qs, 0.0)
        dr_base = b * stride_drb + h * stride_drh + k * stride_drk
        tl.store(
            ddA_row_partial_ptr + dr_base + pid_s * stride_drt + offs_q * stride_drq, tl.sum(P_h, axis=1), mask=q_store
        )
        tl.store(
            ddA_col_partial_ptr + dr_base + pid_q * stride_drt + offs_s * stride_drq, tl.sum(P_h, axis=0), mask=s_store
        )

    out_ptrs = (
        dcb_group_ptr
        + b * stride_dcb_b
        + k * stride_dcb_k
        + g * stride_dcb_g
        + offs_q[:, None] * stride_dcb_q
        + offs_s[None, :] * stride_dcb_s
    )
    store_mask = q_store[:, None] & s_store[None, :]
    tl.store(out_ptrs, dcb_acc.to(dcb_group_ptr.dtype.element_ty), mask=store_mask)


@triton.jit(do_not_specialize=["stride_dah", "stride_seqb", "stride_daoh", "seqlen", "nchunks"])
def _ssd_bwd_dC_kernel(
    dout_ptr,
    B_ptr,
    C_ptr,
    dA_cumsum_ptr,
    states_in_ptr,
    seq_idx_ptr,
    dcb_group_ptr,
    dC_ptr,
    ddA_off_partial_ptr,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_dop,
    stride_Bb,
    stride_Bl,
    stride_Bg,
    stride_Bn,
    stride_Cb,
    stride_Cl,
    stride_Cg,
    stride_Cn,
    stride_dab,
    stride_dah,
    stride_dak,
    stride_daq,
    stride_sb,
    stride_sk,
    stride_sh,
    stride_sp,
    stride_sn,
    stride_seqb,
    stride_seql,
    stride_dcb_b,
    stride_dcb_k,
    stride_dcb_g,
    stride_dcb_q,
    stride_dcb_s,
    stride_dCb,
    stride_dCl,
    stride_dCg,
    stride_dCn,
    stride_daob,
    stride_daoh,
    stride_daok,
    stride_daon,
    stride_daoq,
    seqlen,
    nchunks,
    chunk_size,
    headdim,
    dstate,
    heads_per_group,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_MODE: tl.constexpr,
    SINGLE_P: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_qn = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    pid_bk = tl.program_id(2).to(tl.int64)

    b = pid_bk // nchunks
    k = pid_bk - b * nchunks
    num_n = tl.cdiv(dstate, BLOCK_N)
    pid_q = pid_qn // num_n
    pid_n = pid_qn - pid_q * num_n

    chunk_start = k * chunk_size
    chunk_len = tl.minimum(chunk_size, seqlen - chunk_start)
    if pid_q * BLOCK_Q >= chunk_len:
        return
    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    q_mask = offs_q < chunk_len
    n_mask = offs_n < dstate
    t_q = chunk_start + offs_q

    if HAS_SEQ_IDX:
        seq_q = tl.load(seq_idx_ptr + b * stride_seqb + t_q * stride_seql, mask=q_mask, other=-2)
        seq_chunk_start = tl.load(seq_idx_ptr + b * stride_seqb + chunk_start * stride_seql)
        off_valid = q_mask & (seq_q == seq_chunk_start)
    else:
        off_valid = q_mask

    C_q_ptrs = C_ptr + b * stride_Cb + t_q[:, None] * stride_Cl + g * stride_Cg + offs_n[None, :] * stride_Cn
    C_q = tl.load(C_q_ptrs, mask=off_valid[:, None] & n_mask[None, :], other=0.0)

    dC_acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
    h_start = g * heads_per_group
    p_iters = 1 if SINGLE_P else tl.cdiv(headdim, BLOCK_P)
    q_store = offs_q < chunk_size

    for h_off in range(0, heads_per_group):
        h = h_start + h_off
        dA_base = b * stride_dab + h * stride_dah + k * stride_dak
        dA_q = tl.load(dA_cumsum_ptr + dA_base + offs_q * stride_daq, mask=q_mask, other=0.0)
        off_scale = tl.where(off_valid, tl.exp(dA_q.to(tl.float32)), 0.0)

        s_base = states_in_ptr + b * stride_sb + k * stride_sk + h * stride_sh
        dC_off_h = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
        for p_idx in range(0, p_iters):
            p_start = 0 if SINGLE_P else p_idx * BLOCK_P
            offs_p = p_start + tl.arange(0, BLOCK_P).to(tl.int64)
            p_mask = offs_p < headdim
            do_q_ptrs = (
                dout_ptr + b * stride_dob + t_q[:, None] * stride_dol + h * stride_doh + offs_p[None, :] * stride_dop
            )
            do_q = (
                tl.load(do_q_ptrs, mask=off_valid[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
                * off_scale[:, None]
            )
            S_ptrs = s_base + offs_p[:, None] * stride_sp + offs_n[None, :] * stride_sn
            S_tile = tl.load(S_ptrs, mask=p_mask[:, None] & n_mask[None, :], other=0.0)
            dC_off_h += _dot_fp32(do_q, S_tile, DOT_MODE)

        dC_acc += dC_off_h
        ddA_off_h = tl.where(off_valid, tl.sum(dC_off_h * C_q.to(tl.float32), axis=1), 0.0)
        dao_base = b * stride_daob + h * stride_daoh + k * stride_daok + pid_n * stride_daon
        tl.store(ddA_off_partial_ptr + dao_base + offs_q * stride_daoq, ddA_off_h, mask=q_store)

    dcb_base = dcb_group_ptr + b * stride_dcb_b + k * stride_dcb_k + g * stride_dcb_g
    s_limit = tl.minimum(chunk_len, (pid_q + 1) * BLOCK_Q)
    for s_start in range(0, s_limit, BLOCK_S):
        offs_s = s_start + tl.arange(0, BLOCK_S).to(tl.int64)
        s_mask = offs_s < chunk_len
        t_s = chunk_start + offs_s
        dcb_ptrs = dcb_base + offs_q[:, None] * stride_dcb_q + offs_s[None, :] * stride_dcb_s
        dcb_tile = tl.load(dcb_ptrs, mask=q_mask[:, None] & s_mask[None, :], other=0.0)
        B_ptrs = B_ptr + b * stride_Bb + t_s[:, None] * stride_Bl + g * stride_Bg + offs_n[None, :] * stride_Bn
        B_tile = tl.load(B_ptrs, mask=s_mask[:, None] & n_mask[None, :], other=0.0)
        dC_acc += _dot_fp32(dcb_tile, B_tile, DOT_MODE)

    dC_ptrs = dC_ptr + b * stride_dCb + t_q[:, None] * stride_dCl + g * stride_dCg + offs_n[None, :] * stride_dCn
    tl.store(dC_ptrs, dC_acc.to(dC_ptr.dtype.element_ty), mask=q_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["stride_dth", "stride_seqb", "seqlen", "nchunks"])
def _ssd_bwd_dB_kernel(
    x_ptr,
    C_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    dchunk_states_ptr,
    seq_idx_ptr,
    dcb_group_ptr,
    dB_ptr,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_Cb,
    stride_Cl,
    stride_Cg,
    stride_Cn,
    stride_dtb,
    stride_dth,
    stride_dtk,
    stride_dtq,
    stride_dcb,
    stride_dck,
    stride_dch,
    stride_dcp,
    stride_dcn,
    stride_seqb,
    stride_seql,
    stride_dcb_b,
    stride_dcb_k,
    stride_dcb_g,
    stride_dcb_q,
    stride_dcb_s,
    stride_dBb,
    stride_dBl,
    stride_dBg,
    stride_dBn,
    seqlen,
    nchunks,
    chunk_size,
    headdim,
    dstate,
    heads_per_group,
    HAS_SEQ_IDX: tl.constexpr,
    DOT_MODE: tl.constexpr,
    SINGLE_P: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_qn = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    pid_bk = tl.program_id(2).to(tl.int64)

    b = pid_bk // nchunks
    k = pid_bk - b * nchunks
    num_n = tl.cdiv(dstate, BLOCK_N)
    pid_q = pid_qn // num_n
    pid_n = pid_qn - pid_q * num_n

    chunk_start = k * chunk_size
    chunk_len = tl.minimum(chunk_size, seqlen - chunk_start)
    if pid_q * BLOCK_Q >= chunk_len:
        return
    last_l = chunk_len - 1
    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    q_mask = offs_q < chunk_len
    n_mask = offs_n < dstate
    t_q = chunk_start + offs_q

    if HAS_SEQ_IDX:
        seq_q = tl.load(seq_idx_ptr + b * stride_seqb + t_q * stride_seql, mask=q_mask, other=-2)
        seq_chunk_end = tl.load(seq_idx_ptr + b * stride_seqb + (chunk_start + last_l) * stride_seql)
        cs_valid = q_mask & (seq_q == seq_chunk_end)
    else:
        cs_valid = q_mask

    dB_acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
    h_start = g * heads_per_group
    p_iters = 1 if SINGLE_P else tl.cdiv(headdim, BLOCK_P)

    for h_off in range(0, heads_per_group):
        h = h_start + h_off
        dt_base = b * stride_dtb + h * stride_dth + k * stride_dtk
        dt_q = tl.load(dt_ptr + dt_base + offs_q * stride_dtq, mask=q_mask, other=0.0)
        dA_q = tl.load(dA_cumsum_ptr + dt_base + offs_q * stride_dtq, mask=q_mask, other=0.0)
        dA_end = tl.load(dA_cumsum_ptr + dt_base + last_l * stride_dtq)
        cs_scale = tl.where(cs_valid, dt_q * tl.exp(tl.minimum((dA_end - dA_q).to(tl.float32), 0.0)), 0.0)

        dcs_base = dchunk_states_ptr + b * stride_dcb + k * stride_dck + h * stride_dch
        for p_idx in range(0, p_iters):
            p_start = 0 if SINGLE_P else p_idx * BLOCK_P
            offs_p = p_start + tl.arange(0, BLOCK_P).to(tl.int64)
            p_mask = offs_p < headdim
            x_q_ptrs = x_ptr + b * stride_xb + t_q[:, None] * stride_xl + h * stride_xh + offs_p[None, :] * stride_xp
            x_q = (
                tl.load(x_q_ptrs, mask=cs_valid[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
                * cs_scale[:, None]
            )
            DCS_ptrs = dcs_base + offs_p[:, None] * stride_dcp + offs_n[None, :] * stride_dcn
            DCS_tile = tl.load(DCS_ptrs, mask=p_mask[:, None] & n_mask[None, :], other=0.0)
            dB_acc += _dot_fp32(x_q, DCS_tile, DOT_MODE)

    dcb_base = dcb_group_ptr + b * stride_dcb_b + k * stride_dcb_k + g * stride_dcb_g
    l_begin = pid_q * BLOCK_Q
    for l_start in range(l_begin, chunk_len, BLOCK_S):
        offs_l = l_start + tl.arange(0, BLOCK_S).to(tl.int64)
        l_mask = offs_l < chunk_len
        t_l = chunk_start + offs_l
        dcb_t_tile = tl.load(
            dcb_base + offs_l[None, :] * stride_dcb_q + offs_q[:, None] * stride_dcb_s,
            mask=q_mask[:, None] & l_mask[None, :],
            other=0.0,
        )
        C_ptrs = C_ptr + b * stride_Cb + t_l[:, None] * stride_Cl + g * stride_Cg + offs_n[None, :] * stride_Cn
        C_tile = tl.load(C_ptrs, mask=l_mask[:, None] & n_mask[None, :], other=0.0)
        dB_acc += _dot_fp32(dcb_t_tile, C_tile, DOT_MODE)

    dB_ptrs = dB_ptr + b * stride_dBb + t_q[:, None] * stride_dBl + g * stride_dBg + offs_n[None, :] * stride_dBn
    tl.store(dB_ptrs, dB_acc.to(dB_ptr.dtype.element_ty), mask=q_mask[:, None] & n_mask[None, :])


@triton.jit(
    do_not_specialize=[
        "stride_dtb",
        "stride_dtl",
        "stride_vb",
        "stride_vh",
        "stride_seqb",
        "stride_daob",
        "stride_daoh",
        "stride_drb",
        "stride_drh",
        "stride_epb",
        "stride_eph",
        "stride_dpb",
        "stride_dph",
        "stride_ob",
        "stride_ol",
        "stride_pb",
        "seqlen",
        "nchunks",
    ]
)
def _ssd_bwd_ddt_dA_dtbias_kernel(
    dt_raw_ptr,
    dt_val_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    ddt_x_ptr,
    ddA_cs_neg_ptr,
    ddA_off_partial_ptr,
    ddA_row_partial_ptr,
    ddA_col_partial_ptr,
    ddA_end_partial_ptr,
    ddA_pass_partial_ptr,
    ddt_raw_ptr,
    dA_partial_ptr,
    ddt_bias_partial_ptr,
    stride_dtb,
    stride_dtl,
    stride_dth,
    stride_vb,
    stride_vh,
    stride_vk,
    stride_vq,
    stride_seqb,
    stride_seql,
    stride_daob,
    stride_daoh,
    stride_daok,
    stride_daon,
    stride_daoq,
    stride_drb,
    stride_drh,
    stride_drk,
    stride_drt,
    stride_drq,
    stride_epb,
    stride_eph,
    stride_epk,
    stride_ept,
    stride_dpb,
    stride_dph,
    stride_dpk,
    stride_dpt,
    stride_ob,
    stride_ol,
    stride_oh,
    stride_pb,
    stride_pk,
    stride_ph,
    seqlen,
    nchunks,
    chunk_size,
    dt_min,
    dt_max,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    ROUND_DT_IN_INPUT_DTYPE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    NUM_Q_TILES: tl.constexpr,
    NUM_N_TILES: tl.constexpr,
    NUM_S_TILES: tl.constexpr,
    NUM_PN_TILES: tl.constexpr,
    S_PAD: tl.constexpr,
    PN_PAD: tl.constexpr,
):
    pid_bk = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = pid_bk // nchunks
    k = pid_bk - b * nchunks

    chunk_start = k * chunk_size
    chunk_len = tl.minimum(chunk_size, seqlen - chunk_start)
    last_l = chunk_len - 1
    offs_q = tl.arange(0, Q_PAD).to(tl.int64)
    in_bounds = offs_q < chunk_len
    t = chunk_start + offs_q

    v_base = b * stride_vb + h * stride_vh + k * stride_vk
    ddA_cs = tl.load(ddA_cs_neg_ptr + v_base + offs_q * stride_vq, mask=in_bounds, other=0.0).to(tl.float64)

    dao_base = b * stride_daob + h * stride_daoh + k * stride_daok
    for n_tile in tl.static_range(0, NUM_N_TILES):
        ddA_cs += tl.load(
            ddA_off_partial_ptr + dao_base + n_tile * stride_daon + offs_q * stride_daoq,
            mask=in_bounds,
            other=0.0,
        ).to(tl.float64)

    # _ssd_bwd_dcb_group_kernel writes only lower-triangular tiles (pid_s <= pid_q) with pid_q * BLOCK_Q < chunk_len,
    # leaving all other slots of torch.empty uninitialized; mask them out strictly with other=0.0.
    dr_base = b * stride_drb + h * stride_drh + k * stride_drk
    tile_q = offs_q // BLOCK_Q
    for t_idx in tl.static_range(0, NUM_Q_TILES):
        row_mask = in_bounds & (t_idx <= tile_q)
        ddA_cs += tl.load(
            ddA_row_partial_ptr + dr_base + t_idx * stride_drt + offs_q * stride_drq,
            mask=row_mask,
            other=0.0,
        ).to(tl.float64)
        col_mask = in_bounds & (t_idx >= tile_q) & (t_idx * BLOCK_Q < chunk_len)
        ddA_cs -= tl.load(
            ddA_col_partial_ptr + dr_base + t_idx * stride_drt + offs_q * stride_drq,
            mask=col_mask,
            other=0.0,
        ).to(tl.float64)

    ep_base = b * stride_epb + h * stride_eph + k * stride_epk
    if NUM_S_TILES == 1:
        end_sum = tl.load(ddA_end_partial_ptr + ep_base).to(tl.float64)
    else:
        offs_st = tl.arange(0, S_PAD).to(tl.int64)
        end_sum = tl.sum(
            tl.load(ddA_end_partial_ptr + ep_base + offs_st * stride_ept, mask=offs_st < NUM_S_TILES, other=0.0).to(
                tl.float64
            ),
            axis=0,
        )
    dp_base = b * stride_dpb + h * stride_dph + k * stride_dpk
    if NUM_PN_TILES == 1:
        pass_sum = tl.load(ddA_pass_partial_ptr + dp_base).to(tl.float64)
    else:
        offs_pn = tl.arange(0, PN_PAD).to(tl.int64)
        pass_sum = tl.sum(
            tl.load(ddA_pass_partial_ptr + dp_base + offs_pn * stride_dpt, mask=offs_pn < NUM_PN_TILES, other=0.0).to(
                tl.float64
            ),
            axis=0,
        )
    end_bonus = end_sum + pass_sum
    ddA_cs = tl.where(offs_q == last_l, ddA_cs + end_bonus, ddA_cs)

    if HAS_SEQ_IDX:
        s_cur = tl.load(seq_idx_ptr + b * stride_seqb + t * stride_seql, mask=in_bounds, other=-2)
        t_next = tl.minimum(t + 1, seqlen - 1)
        next_in = (offs_q < last_l) & in_bounds
        s_next = tl.load(seq_idx_ptr + b * stride_seqb + t_next * stride_seql, mask=next_in, other=-3)
        reset_rev = tl.where((offs_q >= last_l) | (s_cur != s_next), 1, 0).to(tl.int32)
        ddA_f64, _ = tl.associative_scan((ddA_cs, reset_rev), axis=0, combine_fn=_seg_cumsum_combine, reverse=True)
    else:
        ddA_f64 = tl.cumsum(ddA_cs, axis=0, reverse=True)

    ddA = tl.where(in_bounds, ddA_f64, 0.0).to(tl.float32)
    dt_val = tl.load(dt_val_ptr + v_base + offs_q * stride_vq, mask=in_bounds, other=0.0)
    ddt_x = tl.load(ddt_x_ptr + v_base + offs_q * stride_vq, mask=in_bounds, other=0.0)
    A_val = tl.load(A_ptr + h).to(tl.float32)

    dA_chunk = tl.sum(ddA * dt_val, axis=0)
    ddt_total = ddt_x + ddA * A_val

    dt_raw = tl.load(dt_raw_ptr + b * stride_dtb + t * stride_dtl + h * stride_dth, mask=in_bounds, other=0.0)
    if HAS_DT_BIAS:
        bias = tl.load(dt_bias_ptr + h).to(dt_raw.dtype)
        dt_pre = (dt_raw + bias).to(tl.float32)
    else:
        dt_pre = dt_raw.to(tl.float32)

    if DT_SOFTPLUS:
        dt_sp = _softplus_fp32(dt_pre)
        sp_grad = tl.sigmoid(dt_pre)
    else:
        dt_sp = dt_pre
        sp_grad = 1.0
    if ROUND_DT_IN_INPUT_DTYPE:
        dt_sp = dt_sp.to(dt_raw.dtype).to(tl.float32)

    clamp_mask = (dt_sp >= dt_min) & (dt_sp <= dt_max)
    ddt_raw = tl.where(in_bounds & clamp_mask, ddt_total * sp_grad, 0.0)

    tl.store(
        ddt_raw_ptr + b * stride_ob + t * stride_ol + h * stride_oh,
        ddt_raw.to(ddt_raw_ptr.dtype.element_ty),
        mask=in_bounds,
    )
    tl.store(dA_partial_ptr + b * stride_pb + k * stride_pk + h * stride_ph, dA_chunk)
    if HAS_DT_BIAS:
        tl.store(ddt_bias_partial_ptr + b * stride_pb + k * stride_pk + h * stride_ph, tl.sum(ddt_raw, axis=0))


@triton.jit(do_not_specialize=["total_bk", "scale_dA_by_A"])
def _ssd_bwd_reduce_params_kernel(
    dA_part_ptr,
    dbias_part_ptr,
    dD_part_ptr,
    A_ptr,
    dA_out_ptr,
    dbias_out_ptr,
    dD_out_ptr,
    total_bk,
    nheads,
    scale_dA_by_A,
    NUM_S_TILES: tl.constexpr,
    BLOCK_BK: tl.constexpr,
    COMPUTE_DA: tl.constexpr,
    COMPUTE_DBIAS: tl.constexpr,
    COMPUTE_DD: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    offs_bk = tl.arange(0, BLOCK_BK).to(tl.int64)
    acc_a = tl.zeros((BLOCK_BK,), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_BK,), dtype=tl.float32)
    acc_d = tl.zeros((BLOCK_BK,), dtype=tl.float32)
    for bk0 in range(0, total_bk, BLOCK_BK):
        bk = bk0 + offs_bk
        mask = bk < total_bk
        idx = bk * nheads + h
        if COMPUTE_DA:
            acc_a += tl.load(dA_part_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_DBIAS:
            acc_b += tl.load(dbias_part_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_DD:
            base_d = idx * NUM_S_TILES
            for t in tl.static_range(NUM_S_TILES):
                acc_d += tl.load(dD_part_ptr + base_d + t, mask=mask, other=0.0).to(tl.float32)
    if COMPUTE_DA:
        val_a = tl.sum(acc_a, axis=0)
        if scale_dA_by_A:
            val_a = val_a * tl.load(A_ptr + h).to(tl.float32)
        tl.store(dA_out_ptr + h, val_a.to(dA_out_ptr.dtype.element_ty))
    if COMPUTE_DBIAS:
        tl.store(dbias_out_ptr + h, tl.sum(acc_b, axis=0).to(dbias_out_ptr.dtype.element_ty))
    if COMPUTE_DD:
        tl.store(dD_out_ptr + h, tl.sum(acc_d, axis=0).to(dD_out_ptr.dtype.element_ty))


def _ensure_last_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _tensor4d_aligned16(t: torch.Tensor) -> bool:
    return (
        (t.data_ptr() & 15) == 0
        and (t.stride(0) & 15) == 0
        and (t.stride(1) & 15) == 0
        and (t.stride(2) & 15) == 0
        and t.stride(3) == 1
        and t.stride(0) != 1
        and t.stride(1) != 1
        and t.stride(2) != 1
    )


def _launch_ssd_cb_fwd(
    B_in: torch.Tensor,
    C_in: torch.Tensor,
    seqlen: int,
    nchunks: int,
    chunk_size: int,
    dstate: int,
    dot_mode: int,
    *,
    slots: list | None = None,
    slot_idx: int = 3,
    dev_idx: int = 0,
) -> torch.Tensor:
    """Precompute lower-triangular group-shared C @ B^T once per chunk (native BF16/FP16 WGMMA under TF32)."""
    batch, _, ngroups, _ = B_in.shape
    device = B_in.device
    block_q = _tile_dim(chunk_size, 64)
    block_s = block_q
    block_n = _tile_dim(dstate, 64)
    num_q_tiles = triton.cdiv(chunk_size, block_q)
    num_lower_tiles = num_q_tiles * (num_q_tiles + 1) // 2
    cb_dot_mode = _native_dot_mode(dot_mode, C_in.dtype, B_in.dtype)
    cb_group = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=device, dtype=torch.float32)
    _fast_call(
        _ssd_cb_fwd_kernel,
        slots,
        slot_idx,
        dev_idx,
        (num_lower_tiles, ngroups, batch * nchunks),
        (
            B_in,
            C_in,
            cb_group,
            B_in.stride(0),
            B_in.stride(1),
            B_in.stride(2),
            B_in.stride(3),
            C_in.stride(0),
            C_in.stride(1),
            C_in.stride(2),
            C_in.stride(3),
            cb_group.stride(0),
            cb_group.stride(1),
            cb_group.stride(2),
            cb_group.stride(3),
            cb_group.stride(4),
            seqlen,
            nchunks,
            chunk_size,
            dstate,
        ),
        {
            "DOT_MODE": cb_dot_mode,
            "SINGLE_N": dstate <= block_n,
            "BLOCK_Q": block_q,
            "BLOCK_S": block_s,
            "BLOCK_N": block_n,
            "num_warps": 4,
            "num_stages": _bwd_stages(device, cb_dot_mode, heavy=False),
        },
    )
    return cb_group


def _ssd_forward_core(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
    seq_idx: torch.Tensor | None,
    dot_mode: int,
    needs_any_grad: bool,
):
    batch, seqlen, nheads, headdim = hidden_states.shape
    ngroups, dstate = B.shape[2], B.shape[3]
    heads_per_group = nheads // ngroups
    nchunks = math.ceil(seqlen / chunk_size)
    q_pad = triton.next_power_of_2(chunk_size)

    x = _ensure_last_contiguous(hidden_states)
    # Compact strided dt views only when backward will save dt outside single-layer GC recompute.
    dt_in = (
        dt.contiguous()
        if dt.stride(-1) != 1 or (needs_any_grad and not in_backward_pass() and dt.stride(-2) > nheads)
        else dt
    )
    B_in = _ensure_last_contiguous(B)
    C_in = _ensure_last_contiguous(C)
    A_c = A if A.is_contiguous() else A.contiguous()
    D_c = (D if D.is_contiguous() else D.contiguous()) if D is not None else A_c
    bias_c = (dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()) if dt_bias is not None else A_c
    init_c = (
        (initial_states if initial_states.is_contiguous() else initial_states.contiguous())
        if initial_states is not None
        else None
    )
    if seq_idx is None:
        seq_c = None
    elif seq_idx.dtype == torch.int32 and seq_idx.is_contiguous():
        seq_c = seq_idx
    else:
        seq_c = seq_idx.to(torch.int32).contiguous()
    seq_arg = seq_c if seq_c is not None else A_c
    s_seqb, s_seql = (seq_c.stride(0), seq_c.stride(1)) if seq_c is not None else (0, 0)
    round_dt = dt_in.dtype != torch.float32

    device = x.device
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    # Pass-1 (no_grad) states_in is only consumed by _dot_fp32(DOT_MODE=0) which casts to bf16 -> bit-exact bf16 store.
    states_dtype = torch.bfloat16 if (not needs_any_grad and dot_mode == _DOT_BF16) else torch.float32
    use_fast = (
        nchunks > 1
        and init_c is None
        and (nheads & 15) == 0
        and (headdim & 15) == 0
        and (dstate & 15) == 0
        and (chunk_size & 15) == 0
        and (dt_in.data_ptr() & 15) == 0
        and dt_in.stride(2) == 1
        and _tensor4d_aligned16(x)
        and _tensor4d_aligned16(B_in)
        and _tensor4d_aligned16(C_in)
        and (seq_c is None or (seq_c.data_ptr() & 15) == 0)
    )
    slots: list | None = None
    if use_fast:
        fwd_key = (
            dev_idx,
            x.dtype,
            dt_in.dtype,
            A_c.dtype,
            D_c.dtype if D is not None else None,
            bias_c.dtype if dt_bias is not None else None,
            states_dtype,
            seq_c is not None,
            dt_softplus,
            dot_mode,
            nheads,
            headdim,
            ngroups,
            dstate,
            chunk_size,
        )
        slots = _FWD_FAST_CACHE.get(fwd_key)
        if slots is None:
            slots = [None, None, None, None, None]
            _FWD_FAST_CACHE[fwd_key] = slots

    dt_out = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    dA_cumsum = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float64)

    _fast_call(
        _ssd_chunk_cumsum_fwd_kernel,
        slots,
        0,
        dev_idx,
        (batch * nchunks, nheads, 1),
        (
            dt_in,
            A_c,
            bias_c,
            seq_arg,
            dt_out,
            dA_cumsum,
            dt_in.stride(0),
            dt_in.stride(1),
            dt_in.stride(2),
            s_seqb,
            s_seql,
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            seqlen,
            nchunks,
            chunk_size,
            dt_min,
            dt_max,
        ),
        {
            "HAS_DT_BIAS": dt_bias is not None,
            "DT_SOFTPLUS": dt_softplus,
            "ROUND_DT_IN_INPUT_DTYPE": round_dt,
            "HAS_SEQ_IDX": seq_c is not None,
            "Q_PAD": q_pad,
            "num_warps": 4,
        },
    )

    block_p = _tile_dim(headdim, 64)
    block_n = _tile_dim(dstate, 64)
    block_n_large = _large_block_n(device, dstate)
    block_k = _tile_dim(chunk_size, 64)
    chunk_states = torch.empty((batch, nchunks, nheads, headdim, dstate), device=device, dtype=torch.float32)
    grid_cs = (nheads, triton.cdiv(headdim, block_p) * triton.cdiv(dstate, block_n_large), batch * nchunks)
    _fast_call(
        _ssd_chunk_state_fwd_kernel,
        slots,
        1,
        dev_idx,
        grid_cs,
        (
            x,
            B_in,
            dt_out,
            dA_cumsum,
            seq_arg,
            chunk_states,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            B_in.stride(0),
            B_in.stride(1),
            B_in.stride(2),
            B_in.stride(3),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            s_seqb,
            s_seql,
            chunk_states.stride(0),
            chunk_states.stride(1),
            chunk_states.stride(2),
            chunk_states.stride(3),
            chunk_states.stride(4),
            seqlen,
            nchunks,
            chunk_size,
            headdim,
            dstate,
            heads_per_group,
        ),
        {
            "HAS_SEQ_IDX": seq_c is not None,
            "DOT_MODE": dot_mode,
            "BLOCK_P": block_p,
            "BLOCK_N": block_n_large,
            "BLOCK_K": block_k,
            "num_warps": 4,
            "num_stages": _bwd_stages(device, dot_mode, heavy=False),
        },
    )

    dim_pn = headdim * dstate
    block_pn = min(512, triton.next_power_of_2(dim_pn))
    states_in = torch.empty((batch, nchunks, nheads, headdim, dstate), device=device, dtype=states_dtype)
    final_states = torch.empty((batch, nheads, headdim, dstate), device=device, dtype=torch.float32)
    cs_flat = chunk_states.view(batch, nchunks, nheads, dim_pn)
    si_flat = states_in.view(batch, nchunks, nheads, dim_pn)
    fs_flat = final_states.view(batch, nheads, dim_pn)
    init_flat = init_c.view(batch, nheads, dim_pn) if init_c is not None else fs_flat
    s_ib, s_ih, s_ipn = (
        (init_flat.stride(0), init_flat.stride(1), init_flat.stride(2)) if init_c is not None else (0, 0, 0)
    )

    _fast_call(
        _ssd_state_passing_fwd_kernel,
        slots,
        2,
        dev_idx,
        (batch, nheads, triton.cdiv(dim_pn, block_pn)),
        (
            cs_flat,
            dA_cumsum,
            init_flat,
            seq_arg,
            si_flat,
            fs_flat,
            cs_flat.stride(0),
            cs_flat.stride(1),
            cs_flat.stride(2),
            cs_flat.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(1),
            dA_cumsum.stride(2),
            dA_cumsum.stride(3),
            s_ib,
            s_ih,
            s_ipn,
            s_seqb,
            s_seql,
            si_flat.stride(0),
            si_flat.stride(1),
            si_flat.stride(2),
            si_flat.stride(3),
            fs_flat.stride(0),
            fs_flat.stride(1),
            fs_flat.stride(2),
            seqlen,
            nchunks,
            chunk_size,
            dim_pn,
        ),
        {
            "HAS_INIT": init_c is not None,
            "HAS_SEQ_IDX": seq_c is not None,
            "BLOCK_PN": block_pn,
            "num_warps": 4,
        },
    )
    del chunk_states, cs_flat

    cb_group = _launch_ssd_cb_fwd(
        B_in, C_in, seqlen, nchunks, chunk_size, dstate, dot_mode, slots=slots, slot_idx=3, dev_idx=dev_idx
    )
    h_tile = 2 if heads_per_group % 2 == 0 else 1
    block_m = _tile_dim(chunk_size, 64)
    block_s = block_m
    out = torch.empty((batch, seqlen, nheads, headdim), device=device, dtype=x.dtype)
    grid_scan = (
        nheads // h_tile,
        triton.cdiv(chunk_size, block_m) * triton.cdiv(headdim, block_p),
        batch * nchunks,
    )
    _fast_call(
        _ssd_chunk_scan_fwd_kernel,
        slots,
        4,
        dev_idx,
        grid_scan,
        (
            x,
            C_in,
            cb_group,
            dt_out,
            dA_cumsum,
            states_in,
            D_c,
            seq_arg,
            out,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            C_in.stride(0),
            C_in.stride(1),
            C_in.stride(2),
            C_in.stride(3),
            cb_group.stride(0),
            cb_group.stride(1),
            cb_group.stride(2),
            cb_group.stride(3),
            cb_group.stride(4),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            states_in.stride(0),
            states_in.stride(1),
            states_in.stride(2),
            states_in.stride(3),
            states_in.stride(4),
            s_seqb,
            s_seql,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            seqlen,
            nchunks,
            chunk_size,
            headdim,
            dstate,
            heads_per_group,
        ),
        {
            "HAS_D": D is not None,
            "HAS_SEQ_IDX": seq_c is not None,
            "DOT_MODE": dot_mode,
            "H_TILE": h_tile,
            "BLOCK_M": block_m,
            "BLOCK_P": block_p,
            "BLOCK_S": block_s,
            "BLOCK_N": block_n,
            "num_warps": 4,
            "num_stages": _bwd_stages(device, dot_mode, heavy=False),
        },
    )
    # Keep cb_group across single-layer GC recompute -> immediate backward (0 steady VRAM, skips 23 GEMMs/step).
    keep_cb = needs_any_grad and in_backward_pass()
    saved_cb = cb_group if keep_cb else None
    if not keep_cb:
        del cb_group

    return (
        out,
        final_states,
        (
            x,
            dt_in,
            A_c,
            B_in,
            C_in,
            D_c if D is not None else None,
            bias_c if dt_bias is not None else None,
            seq_c,
            dt_out,
            dA_cumsum,
            states_in,
        ),
        saved_cb,
        init_c,
    )


def _ssd_backward_core(
    x: torch.Tensor,
    dt_in: torch.Tensor,
    A_c: torch.Tensor,
    B_in: torch.Tensor,
    C_in: torch.Tensor,
    D_c: torch.Tensor | None,
    bias_c: torch.Tensor | None,
    seq_c: torch.Tensor | None,
    dt_out: torch.Tensor,
    dA_cumsum: torch.Tensor,
    states_in: torch.Tensor,
    saved_cb_group: torch.Tensor | None,
    dout: torch.Tensor,
    dfinal: torch.Tensor | None,
    chunk_size: int,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
    dot_mode: int,
    need_dA: bool,
    compute_dD: bool,
    need_ddt_bias: bool,
    need_dinit: bool,
    init_dtype: torch.dtype,
    *,
    dx_out: torch.Tensor | None = None,
    dB_out: torch.Tensor | None = None,
    dC_out: torch.Tensor | None = None,
    ddt_out: torch.Tensor | None = None,
    scale_dA_by_A: bool = False,
):
    batch, seqlen, nheads, headdim = x.shape
    ngroups, dstate = B_in.shape[2], B_in.shape[3]
    heads_per_group = nheads // ngroups
    nchunks = math.ceil(seqlen / chunk_size)
    q_pad = triton.next_power_of_2(chunk_size)
    round_dt = dt_in.dtype != torch.float32
    device = x.device
    dev_idx = cuda_device_index(device)

    seq_arg = seq_c if seq_c is not None else A_c
    s_seqb, s_seql = (seq_c.stride(0), seq_c.stride(1)) if seq_c is not None else (0, 0)

    block_p = _tile_dim(headdim, 64)
    block_n = _tile_dim(dstate, 64)
    block_n_large = _large_block_n(device, dstate)
    block_k = _tile_dim(chunk_size, 64)

    dx = dx_out if dx_out is not None else torch.empty((batch, seqlen, nheads, headdim), device=device, dtype=x.dtype)
    dB = (
        dB_out
        if dB_out is not None
        else torch.empty((batch, seqlen, ngroups, dstate), device=device, dtype=B_in.dtype)
    )
    dC = (
        dC_out
        if dC_out is not None
        else torch.empty((batch, seqlen, ngroups, dstate), device=device, dtype=C_in.dtype)
    )
    ddt_raw = (
        ddt_out if ddt_out is not None else torch.empty((batch, seqlen, nheads), device=device, dtype=dt_in.dtype)
    )

    # Bit-exact BF16 intermediates under DOT_MODE == 0 (all consumers cast directly to tl.bfloat16 inside _dot_fp32).
    interm_dtype = torch.bfloat16 if dot_mode == _DOT_BF16 else torch.float32
    use_fast = (
        nchunks > 1
        and dfinal is None
        and not need_dinit
        and (nheads & 15) == 0
        and (headdim & 15) == 0
        and (dstate & 15) == 0
        and (chunk_size & 15) == 0
        and (dt_in.data_ptr() & 15) == 0
        and dt_in.stride(2) == 1
        and (ddt_raw.data_ptr() & 15) == 0
        and ddt_raw.stride(2) == 1
        and _tensor4d_aligned16(x)
        and _tensor4d_aligned16(B_in)
        and _tensor4d_aligned16(C_in)
        and _tensor4d_aligned16(dout)
        and _tensor4d_aligned16(dx)
        and _tensor4d_aligned16(dB)
        and _tensor4d_aligned16(dC)
        and (seq_c is None or (seq_c.data_ptr() & 15) == 0)
    )
    slots: list | None = None
    if use_fast:
        bwd_key = (
            dev_idx,
            x.dtype,
            dout.dtype,
            dt_in.dtype,
            A_c.dtype,
            D_c.dtype if D_c is not None else None,
            bias_c.dtype if bias_c is not None else None,
            states_in.dtype,
            interm_dtype,
            seq_c is not None,
            need_dA,
            need_ddt_bias,
            compute_dD,
            dt_softplus,
            dot_mode,
            nheads,
            headdim,
            ngroups,
            dstate,
            chunk_size,
        )
        slots = _BWD_FAST_CACHE.get(bwd_key)
        if slots is None:
            slots = [None] * 9
            _BWD_FAST_CACHE[bwd_key] = slots

    # 1. Incoming state gradient from off-diagonal y_off.
    dstates_in = torch.empty((batch, nchunks, nheads, headdim, dstate), device=device, dtype=torch.float32)
    grid_ds = (nheads, triton.cdiv(headdim, block_p) * triton.cdiv(dstate, block_n_large), batch * nchunks)
    _fast_call(
        _ssd_bwd_dstates_kernel,
        slots,
        0,
        dev_idx,
        grid_ds,
        (
            dout,
            C_in,
            dA_cumsum,
            seq_arg,
            dstates_in,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            C_in.stride(0),
            C_in.stride(1),
            C_in.stride(2),
            C_in.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(1),
            dA_cumsum.stride(2),
            dA_cumsum.stride(3),
            s_seqb,
            s_seql,
            dstates_in.stride(0),
            dstates_in.stride(1),
            dstates_in.stride(2),
            dstates_in.stride(3),
            dstates_in.stride(4),
            seqlen,
            nchunks,
            chunk_size,
            headdim,
            dstate,
            heads_per_group,
        ),
        {
            "HAS_SEQ_IDX": seq_c is not None,
            "DOT_MODE": dot_mode,
            "BLOCK_P": block_p,
            "BLOCK_N": block_n_large,
            "BLOCK_K": block_k,
            "num_warps": 4,
            "num_stages": _bwd_stages(device, dot_mode, heavy=False),
        },
    )

    # 2. Reverse inter-chunk state passing.
    dim_pn = headdim * dstate
    block_pn = min(512, triton.next_power_of_2(dim_pn))
    num_pn_tiles = triton.cdiv(dim_pn, block_pn)
    dchunk_states = torch.empty((batch, nchunks, nheads, headdim, dstate), device=device, dtype=interm_dtype)
    ddA_pass_partial = torch.empty((batch, nheads, nchunks, num_pn_tiles), device=device, dtype=torch.float32)
    dinit_states = (
        torch.empty((batch, nheads, headdim, dstate), device=device, dtype=torch.float32) if need_dinit else None
    )

    si_flat = states_in.view(batch, nchunks, nheads, dim_pn)
    dsi_flat = dstates_in.view(batch, nchunks, nheads, dim_pn)
    dcs_flat = dchunk_states.view(batch, nchunks, nheads, dim_pn)
    df_flat = dfinal.view(batch, nheads, dim_pn) if dfinal is not None else dcs_flat[:, 0]
    di_flat = dinit_states.view(batch, nheads, dim_pn) if dinit_states is not None else dcs_flat[:, 0]
    s_dfb, s_dfh, s_dfpn = (
        (df_flat.stride(0), df_flat.stride(1), df_flat.stride(2)) if dfinal is not None else (0, 0, 0)
    )
    s_dib, s_dih, s_dipn = (di_flat.stride(0), di_flat.stride(1), di_flat.stride(2)) if need_dinit else (0, 0, 0)

    _fast_call(
        _ssd_state_passing_bwd_kernel,
        slots,
        1,
        dev_idx,
        (batch, nheads, num_pn_tiles),
        (
            si_flat,
            dsi_flat,
            dA_cumsum,
            df_flat,
            seq_arg,
            dcs_flat,
            ddA_pass_partial,
            di_flat,
            si_flat.stride(0),
            si_flat.stride(1),
            si_flat.stride(2),
            si_flat.stride(3),
            dsi_flat.stride(0),
            dsi_flat.stride(1),
            dsi_flat.stride(2),
            dsi_flat.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(1),
            dA_cumsum.stride(2),
            dA_cumsum.stride(3),
            s_dfb,
            s_dfh,
            s_dfpn,
            s_seqb,
            s_seql,
            dcs_flat.stride(0),
            dcs_flat.stride(1),
            dcs_flat.stride(2),
            dcs_flat.stride(3),
            ddA_pass_partial.stride(0),
            ddA_pass_partial.stride(1),
            ddA_pass_partial.stride(2),
            ddA_pass_partial.stride(3),
            s_dib,
            s_dih,
            s_dipn,
            seqlen,
            nchunks,
            chunk_size,
            dim_pn,
        ),
        {
            "HAS_DFINAL": dfinal is not None,
            "HAS_DINIT": need_dinit,
            "HAS_SEQ_IDX": seq_c is not None,
            "BLOCK_PN": block_pn,
            "num_warps": 4,
        },
    )
    del dstates_in, dsi_flat

    # 3a. Reuse cb_group saved from GC recompute when present, otherwise recompute once for bwd_dx + bwd_dcb_group.
    if saved_cb_group is not None:
        cb_group = saved_cb_group
    else:
        cb_group = _launch_ssd_cb_fwd(
            B_in, C_in, seqlen, nchunks, chunk_size, dstate, dot_mode, slots=slots, slot_idx=2, dev_idx=dev_idx
        )

    # 3b. Fused dx, ddt_from_x, strict chunk-state ddA_cs_neg/ddA_end, and partial dD.
    block_s = _tile_dim(chunk_size, 64)
    block_l = block_s
    num_s_tiles = triton.cdiv(chunk_size, block_s)
    ddt_x = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    ddA_cs_neg = torch.empty((batch, nheads, nchunks, chunk_size), device=device, dtype=torch.float32)
    ddA_end_partial = torch.empty((batch, nheads, nchunks, num_s_tiles), device=device, dtype=torch.float32)
    dD_partial = (
        torch.empty((batch, nchunks, nheads, num_s_tiles), device=device, dtype=torch.float32)
        if compute_dD
        else ddA_end_partial
    )
    s_dDb, s_dDk, s_dDh, s_dDt = (
        (dD_partial.stride(0), dD_partial.stride(1), dD_partial.stride(2), dD_partial.stride(3))
        if compute_dD
        else (0, 0, 0, 0)
    )
    D_arg = D_c if D_c is not None else A_c

    _fast_call(
        _ssd_bwd_dx_ddt_dA_dD_kernel,
        slots,
        3,
        dev_idx,
        (nheads, num_s_tiles, batch * nchunks),
        (
            x,
            dout,
            B_in,
            cb_group,
            dt_out,
            dA_cumsum,
            dchunk_states,
            D_arg,
            seq_arg,
            dx,
            ddt_x,
            ddA_cs_neg,
            ddA_end_partial,
            dD_partial,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            B_in.stride(0),
            B_in.stride(1),
            B_in.stride(2),
            B_in.stride(3),
            cb_group.stride(0),
            cb_group.stride(1),
            cb_group.stride(2),
            cb_group.stride(3),
            cb_group.stride(4),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            dchunk_states.stride(0),
            dchunk_states.stride(1),
            dchunk_states.stride(2),
            dchunk_states.stride(3),
            dchunk_states.stride(4),
            s_seqb,
            s_seql,
            dx.stride(0),
            dx.stride(1),
            dx.stride(2),
            dx.stride(3),
            ddA_end_partial.stride(0),
            ddA_end_partial.stride(1),
            ddA_end_partial.stride(2),
            ddA_end_partial.stride(3),
            s_dDb,
            s_dDk,
            s_dDh,
            s_dDt,
            seqlen,
            nchunks,
            chunk_size,
            headdim,
            dstate,
            heads_per_group,
        ),
        {
            "HAS_D": D_c is not None,
            "COMPUTE_DD": compute_dD,
            "HAS_SEQ_IDX": seq_c is not None,
            "DOT_MODE": dot_mode,
            "SINGLE_P": headdim <= block_p,
            "BLOCK_S": block_s,
            "BLOCK_L": block_l,
            "BLOCK_P": block_p,
            "BLOCK_N": block_n,
            "num_warps": 4,
            "num_stages": _bwd_stages(device, dot_mode, heavy=False),
        },
    )

    # 4a. Group-summed lower-triangular dcb_group[b, k, g, q, s] + strict lower-triangular intra-chunk ddA partials.
    block_q = _tile_dim(chunk_size, 64)
    num_q_tiles = triton.cdiv(chunk_size, block_q)
    num_n_tiles = triton.cdiv(dstate, block_n_large)
    num_lower_tiles = num_q_tiles * (num_q_tiles + 1) // 2
    do_x_dot_mode = _native_dot_mode(dot_mode, dout.dtype, x.dtype)
    dcb_group = torch.empty((batch, nchunks, ngroups, chunk_size, chunk_size), device=device, dtype=interm_dtype)
    ddA_row_partial = torch.empty(
        (batch, nheads, nchunks, num_q_tiles, chunk_size), device=device, dtype=torch.float32
    )
    ddA_col_partial = torch.empty(
        (batch, nheads, nchunks, num_q_tiles, chunk_size), device=device, dtype=torch.float32
    )
    _fast_call(
        _ssd_bwd_dcb_group_kernel,
        slots,
        4,
        dev_idx,
        (num_lower_tiles, ngroups, batch * nchunks),
        (
            x,
            dout,
            cb_group,
            dt_out,
            dA_cumsum,
            seq_arg,
            dcb_group,
            ddA_row_partial,
            ddA_col_partial,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            cb_group.stride(0),
            cb_group.stride(1),
            cb_group.stride(2),
            cb_group.stride(3),
            cb_group.stride(4),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            s_seqb,
            s_seql,
            dcb_group.stride(0),
            dcb_group.stride(1),
            dcb_group.stride(2),
            dcb_group.stride(3),
            dcb_group.stride(4),
            ddA_row_partial.stride(0),
            ddA_row_partial.stride(1),
            ddA_row_partial.stride(2),
            ddA_row_partial.stride(3),
            ddA_row_partial.stride(4),
            seqlen,
            nchunks,
            chunk_size,
            headdim,
            heads_per_group,
        ),
        {
            "HAS_SEQ_IDX": seq_c is not None,
            "DOT_MODE": do_x_dot_mode,
            "SINGLE_P": headdim <= block_p,
            "BLOCK_Q": block_q,
            "BLOCK_S": block_s,
            "BLOCK_P": block_p,
            "num_warps": 4,
            "num_stages": _bwd_stages(device, do_x_dot_mode, heavy=False),
        },
    )
    del cb_group

    # 4b. Split single-accumulator dC (+ off-diagonal ddA partial) and dB kernels reusing dcb_group.
    ddA_off_partial = torch.empty(
        (batch, nheads, nchunks, num_n_tiles, chunk_size), device=device, dtype=torch.float32
    )
    grid_bc = (num_q_tiles * num_n_tiles, ngroups, batch * nchunks)
    bc_stages = 2 if block_n_large > 64 else _bwd_stages(device, dot_mode, heavy=False)
    _fast_call(
        _ssd_bwd_dC_kernel,
        slots,
        5,
        dev_idx,
        grid_bc,
        (
            dout,
            B_in,
            C_in,
            dA_cumsum,
            states_in,
            seq_arg,
            dcb_group,
            dC,
            ddA_off_partial,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            B_in.stride(0),
            B_in.stride(1),
            B_in.stride(2),
            B_in.stride(3),
            C_in.stride(0),
            C_in.stride(1),
            C_in.stride(2),
            C_in.stride(3),
            dA_cumsum.stride(0),
            dA_cumsum.stride(1),
            dA_cumsum.stride(2),
            dA_cumsum.stride(3),
            states_in.stride(0),
            states_in.stride(1),
            states_in.stride(2),
            states_in.stride(3),
            states_in.stride(4),
            s_seqb,
            s_seql,
            dcb_group.stride(0),
            dcb_group.stride(1),
            dcb_group.stride(2),
            dcb_group.stride(3),
            dcb_group.stride(4),
            dC.stride(0),
            dC.stride(1),
            dC.stride(2),
            dC.stride(3),
            ddA_off_partial.stride(0),
            ddA_off_partial.stride(1),
            ddA_off_partial.stride(2),
            ddA_off_partial.stride(3),
            ddA_off_partial.stride(4),
            seqlen,
            nchunks,
            chunk_size,
            headdim,
            dstate,
            heads_per_group,
        ),
        {
            "HAS_SEQ_IDX": seq_c is not None,
            "DOT_MODE": dot_mode,
            "SINGLE_P": headdim <= block_p,
            "BLOCK_Q": block_q,
            "BLOCK_S": block_s,
            "BLOCK_P": block_p,
            "BLOCK_N": block_n_large,
            "num_warps": 4,
            "num_stages": bc_stages,
        },
    )
    _fast_call(
        _ssd_bwd_dB_kernel,
        slots,
        6,
        dev_idx,
        grid_bc,
        (
            x,
            C_in,
            dt_out,
            dA_cumsum,
            dchunk_states,
            seq_arg,
            dcb_group,
            dB,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            C_in.stride(0),
            C_in.stride(1),
            C_in.stride(2),
            C_in.stride(3),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            dchunk_states.stride(0),
            dchunk_states.stride(1),
            dchunk_states.stride(2),
            dchunk_states.stride(3),
            dchunk_states.stride(4),
            s_seqb,
            s_seql,
            dcb_group.stride(0),
            dcb_group.stride(1),
            dcb_group.stride(2),
            dcb_group.stride(3),
            dcb_group.stride(4),
            dB.stride(0),
            dB.stride(1),
            dB.stride(2),
            dB.stride(3),
            seqlen,
            nchunks,
            chunk_size,
            headdim,
            dstate,
            heads_per_group,
        ),
        {
            "HAS_SEQ_IDX": seq_c is not None,
            "DOT_MODE": dot_mode,
            "SINGLE_P": headdim <= block_p,
            "BLOCK_Q": block_q,
            "BLOCK_S": block_s,
            "BLOCK_P": block_p,
            "BLOCK_N": block_n_large,
            "num_warps": 4,
            "num_stages": bc_stages,
        },
    )
    del dcb_group, dchunk_states, dcs_flat

    # 5. Fused FP64 cancellation-free assembly + reverse segmented cumsum for ddA and chain rule to ddt_raw, dA, ddt_bias.
    if bias_c is not None:
        packed_partials = torch.empty((2, batch, nchunks, nheads), device=device, dtype=torch.float32)
        dA_partial = packed_partials[0]
        ddt_bias_partial = packed_partials[1]
    else:
        packed_partials = None
        dA_partial = torch.empty((batch, nchunks, nheads), device=device, dtype=torch.float32)
        ddt_bias_partial = dA_partial
    bias_arg = bias_c if bias_c is not None else A_c
    s_pad = max(2, triton.next_power_of_2(num_s_tiles))
    pn_pad = max(2, triton.next_power_of_2(num_pn_tiles))

    _fast_call(
        _ssd_bwd_ddt_dA_dtbias_kernel,
        slots,
        7,
        dev_idx,
        (batch * nchunks, nheads, 1),
        (
            dt_in,
            dt_out,
            A_c,
            bias_arg,
            seq_arg,
            ddt_x,
            ddA_cs_neg,
            ddA_off_partial,
            ddA_row_partial,
            ddA_col_partial,
            ddA_end_partial,
            ddA_pass_partial,
            ddt_raw,
            dA_partial,
            ddt_bias_partial,
            dt_in.stride(0),
            dt_in.stride(1),
            dt_in.stride(2),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            s_seqb,
            s_seql,
            ddA_off_partial.stride(0),
            ddA_off_partial.stride(1),
            ddA_off_partial.stride(2),
            ddA_off_partial.stride(3),
            ddA_off_partial.stride(4),
            ddA_row_partial.stride(0),
            ddA_row_partial.stride(1),
            ddA_row_partial.stride(2),
            ddA_row_partial.stride(3),
            ddA_row_partial.stride(4),
            ddA_end_partial.stride(0),
            ddA_end_partial.stride(1),
            ddA_end_partial.stride(2),
            ddA_end_partial.stride(3),
            ddA_pass_partial.stride(0),
            ddA_pass_partial.stride(1),
            ddA_pass_partial.stride(2),
            ddA_pass_partial.stride(3),
            ddt_raw.stride(0),
            ddt_raw.stride(1),
            ddt_raw.stride(2),
            dA_partial.stride(0),
            dA_partial.stride(1),
            dA_partial.stride(2),
            seqlen,
            nchunks,
            chunk_size,
            dt_min,
            dt_max,
        ),
        {
            "HAS_DT_BIAS": bias_c is not None,
            "DT_SOFTPLUS": dt_softplus,
            "ROUND_DT_IN_INPUT_DTYPE": round_dt,
            "HAS_SEQ_IDX": seq_c is not None,
            "Q_PAD": q_pad,
            "BLOCK_Q": block_q,
            "NUM_Q_TILES": num_q_tiles,
            "NUM_N_TILES": num_n_tiles,
            "NUM_S_TILES": num_s_tiles,
            "NUM_PN_TILES": num_pn_tiles,
            "S_PAD": s_pad,
            "PN_PAD": pn_pad,
            "num_warps": 4,
        },
    )
    del ddA_cs_neg, ddA_off_partial, ddA_row_partial, ddA_col_partial, ddA_end_partial, ddA_pass_partial

    do_dbias = bias_c is not None and need_ddt_bias
    if need_dA or do_dbias or compute_dD:
        dA = torch.empty((nheads,), device=device, dtype=A_c.dtype) if need_dA else None
        ddt_bias = torch.empty((nheads,), device=device, dtype=bias_c.dtype) if do_dbias else None
        dD = torch.empty((nheads,), device=device, dtype=D_c.dtype) if compute_dD else None
        _fast_call(
            _ssd_bwd_reduce_params_kernel,
            slots,
            8,
            dev_idx,
            (nheads, 1, 1),
            (
                dA_partial,
                ddt_bias_partial,
                dD_partial,
                A_c,
                dA if dA is not None else dA_partial,
                ddt_bias if ddt_bias is not None else ddt_bias_partial,
                dD if dD is not None else dD_partial,
                batch * nchunks,
                nheads,
                int(scale_dA_by_A),
            ),
            {
                "NUM_S_TILES": num_s_tiles,
                "BLOCK_BK": 64,
                "COMPUTE_DA": need_dA,
                "COMPUTE_DBIAS": do_dbias,
                "COMPUTE_DD": compute_dD,
                "num_warps": 4,
            },
        )
    else:
        dA = None
        ddt_bias = None
        dD = None
    dinit = dinit_states.to(init_dtype) if dinit_states is not None else None
    return dx, ddt_raw, dA, dB, dC, dD, ddt_bias, dinit


class _Mamba2SSD(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        chunk_size: int,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        dt_softplus: bool,
        dt_min: float,
        dt_max: float,
        return_final_states: bool,
        seq_idx: torch.Tensor | None,
        dot_mode: int,
    ):
        batch, seqlen, nheads, headdim = hidden_states.shape
        ngroups = B.shape[2]
        if nheads % ngroups != 0:
            raise ValueError(f"nheads ({nheads}) must be divisible by ngroups ({ngroups})")
        if seq_idx is not None and tuple(seq_idx.shape) != (batch, seqlen):
            raise ValueError(f"seq_idx shape {tuple(seq_idx.shape)} does not match (batch, seqlen)={(batch, seqlen)}")
        if seqlen == 0:
            empty_out = torch.empty(
                (batch, 0, nheads, headdim), device=hidden_states.device, dtype=hidden_states.dtype
            )
            if return_final_states:
                final = (
                    initial_states.to(dtype=torch.float32, device=hidden_states.device).clone()
                    if initial_states is not None
                    else torch.zeros(
                        (batch, nheads, headdim, B.shape[3]), device=hidden_states.device, dtype=torch.float32
                    )
                )
                return empty_out, final
            return empty_out

        needs_any_grad = any(ctx.needs_input_grad)
        out, final_states, saved, saved_cb, init_c = _ssd_forward_core(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            initial_states,
            dt_softplus,
            dt_min,
            dt_max,
            seq_idx,
            dot_mode,
            needs_any_grad,
        )
        if needs_any_grad:
            ctx.save_for_backward(*saved)
            ctx._cached_cb_group = saved_cb
            ctx.chunk_size = chunk_size
            ctx.dt_softplus = dt_softplus
            ctx.dt_min = dt_min
            ctx.dt_max = dt_max
            ctx.return_final_states = return_final_states
            ctx.has_init = init_c is not None
            ctx.init_dtype = init_c.dtype if init_c is not None else torch.float32
            ctx.dot_mode = dot_mode

        if return_final_states:
            return out, final_states
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        x, dt_in, A_c, B_in, C_in, D_c, bias_c, seq_c, dt_out, dA_cumsum, states_in = ctx.saved_tensors
        saved_cb = getattr(ctx, "_cached_cb_group", None)
        ctx._cached_cb_group = None
        dout = _ensure_last_contiguous(grad_outputs[0])
        dfinal = grad_outputs[1].contiguous() if (ctx.return_final_states and grad_outputs[1] is not None) else None
        dx, ddt_raw, dA, dB, dC, dD, ddt_bias, dinit = _ssd_backward_core(
            x,
            dt_in,
            A_c,
            B_in,
            C_in,
            D_c,
            bias_c,
            seq_c,
            dt_out,
            dA_cumsum,
            states_in,
            saved_cb,
            dout,
            dfinal,
            ctx.chunk_size,
            ctx.dt_softplus,
            ctx.dt_min,
            ctx.dt_max,
            ctx.dot_mode,
            need_dA=ctx.needs_input_grad[2],
            compute_dD=D_c is not None and ctx.needs_input_grad[6],
            need_ddt_bias=bias_c is not None and ctx.needs_input_grad[7],
            need_dinit=ctx.has_init and ctx.needs_input_grad[8],
            init_dtype=ctx.init_dtype,
        )
        return (
            dx,
            ddt_raw,
            dA,
            dB,
            dC,
            None,
            dD,
            ddt_bias,
            dinit,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _Mamba2SSDPackedXBC(torch.autograd.Function):
    """Fused split + Mamba-2 SSD for packed ``[B, L, H*P + 2*G*N]`` conv1d outputs.

    Writes ``dx``, ``dB``, and ``dC`` directly into strided views of a single ``d_xbc`` buffer during backward,
    eliminating PyTorch's ``SplitBackward0`` ``torch.cat`` allocation and HBM copy (~20 GB/step at 32k).
    """

    @staticmethod
    def forward(
        ctx,
        xbc: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        nheads: int,
        headdim: int,
        ngroups: int,
        dstate: int,
        chunk_size: int,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_min: float,
        dt_max: float,
        seq_idx: torch.Tensor | None,
        dot_mode: int,
    ):
        batch, seqlen, total_dim = xbc.shape
        d_inner = nheads * headdim
        gn = ngroups * dstate
        if total_dim != d_inner + 2 * gn:
            raise ValueError(f"packed xbc width {total_dim} != {d_inner + 2 * gn}")
        if seqlen == 0:
            return torch.empty((batch, 0, nheads, headdim), device=xbc.device, dtype=xbc.dtype)
        xbc_c = _ensure_last_contiguous(xbc)
        x = xbc_c[..., :d_inner].view(batch, seqlen, nheads, headdim)
        B = xbc_c[..., d_inner : d_inner + gn].view(batch, seqlen, ngroups, dstate)
        C = xbc_c[..., d_inner + gn :].view(batch, seqlen, ngroups, dstate)
        needs_any_grad = any(ctx.needs_input_grad)
        out, _final, saved, saved_cb, _init = _ssd_forward_core(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            None,
            dt_softplus,
            dt_min,
            dt_max,
            seq_idx,
            dot_mode,
            needs_any_grad,
        )
        if needs_any_grad:
            ctx.save_for_backward(*saved)
            ctx._cached_cb_group = saved_cb
            ctx.chunk_size = chunk_size
            ctx.dt_softplus = dt_softplus
            ctx.dt_min = dt_min
            ctx.dt_max = dt_max
            ctx.dot_mode = dot_mode
            ctx.xbc_shape = xbc_c.shape
            ctx.xbc_dtype = xbc_c.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x, dt_in, A_c, B_in, C_in, D_c, bias_c, seq_c, dt_out, dA_cumsum, states_in = ctx.saved_tensors
        saved_cb = getattr(ctx, "_cached_cb_group", None)
        ctx._cached_cb_group = None
        dout = _ensure_last_contiguous(grad_output)
        batch, seqlen, nheads, headdim = x.shape
        ngroups, dstate = B_in.shape[2], B_in.shape[3]
        d_inner = nheads * headdim
        gn = ngroups * dstate
        d_xbc = torch.empty(ctx.xbc_shape, device=x.device, dtype=ctx.xbc_dtype)
        dx_view = d_xbc[..., :d_inner].view(batch, seqlen, nheads, headdim)
        dB_view = d_xbc[..., d_inner : d_inner + gn].view(batch, seqlen, ngroups, dstate)
        dC_view = d_xbc[..., d_inner + gn :].view(batch, seqlen, ngroups, dstate)
        _, ddt_raw, dA, _, _, dD, ddt_bias, _ = _ssd_backward_core(
            x,
            dt_in,
            A_c,
            B_in,
            C_in,
            D_c,
            bias_c,
            seq_c,
            dt_out,
            dA_cumsum,
            states_in,
            saved_cb,
            dout,
            None,
            ctx.chunk_size,
            ctx.dt_softplus,
            ctx.dt_min,
            ctx.dt_max,
            ctx.dot_mode,
            need_dA=ctx.needs_input_grad[2],
            compute_dD=D_c is not None and ctx.needs_input_grad[8],
            need_ddt_bias=bias_c is not None and ctx.needs_input_grad[9],
            need_dinit=False,
            init_dtype=torch.float32,
            dx_out=dx_view,
            dB_out=dB_view,
            dC_out=dC_view,
        )
        return (
            d_xbc,
            ddt_raw,
            dA,
            None,
            None,
            None,
            None,
            None,
            dD,
            ddt_bias,
            None,
            None,
            None,
            None,
            None,
        )


def mamba2_ssd_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
    precision: str = "auto",
):
    """Fused Triton Mamba-2 SSD chunk scan matching Nemotron-H's grouped per-document scan."""
    dot_mode = resolve_mamba2_dot_mode(precision, hidden_states.dtype)
    return _Mamba2SSD.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        chunk_size,
        D,
        dt_bias,
        initial_states,
        dt_softplus,
        float(dt_limit[0]),
        float(dt_limit[1]),
        return_final_states,
        seq_idx,
        dot_mode,
    )


def mamba2_ssd_chunk_scan_packed_xbc(
    xbc: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    nheads: int,
    headdim: int,
    ngroups: int,
    dstate: int,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    seq_idx: torch.Tensor | None = None,
    precision: str = "auto",
) -> torch.Tensor:
    """Packed-XBC Mamba-2 SSD chunk scan avoiding ``SplitBackward0`` ``torch.cat([dx, dB, dC])``."""
    dot_mode = resolve_mamba2_dot_mode(precision, xbc.dtype)
    return _Mamba2SSDPackedXBC.apply(
        xbc,
        dt,
        A,
        nheads,
        headdim,
        ngroups,
        dstate,
        chunk_size,
        D,
        dt_bias,
        dt_softplus,
        float(dt_limit[0]),
        float(dt_limit[1]),
        seq_idx,
        dot_mode,
    )


def warm_mamba2_ssd_kernels(
    device: torch.device,
    dtype: torch.dtype,
    nheads: int,
    headdim: int,
    ngroups: int,
    dstate: int,
    chunk_size: int,
    d_dtype: torch.dtype | None = None,
    dt_bias_dtype: torch.dtype | None = None,
    d_requires_grad: bool = True,
    precision: str = "auto",
) -> None:
    """Compile Mamba-2 SSD forward (Pass-1 no_grad + Pass-2 grad) and backward kernels past ==1 chunk specialization."""
    seqlen = 2 * chunk_size
    d_dt = d_dtype or dtype
    bias_dt = dt_bias_dtype or dtype
    for has_seq_idx in (False, True):
        x = torch.zeros(1, seqlen, nheads, headdim, device=device, dtype=dtype, requires_grad=True)
        dt = torch.zeros(1, seqlen, nheads, device=device, dtype=dtype, requires_grad=True)
        A = -torch.ones(nheads, device=device, dtype=torch.float32, requires_grad=True)
        B = torch.zeros(1, seqlen, ngroups, dstate, device=device, dtype=dtype, requires_grad=True)
        C = torch.zeros(1, seqlen, ngroups, dstate, device=device, dtype=dtype, requires_grad=True)
        D = torch.ones(nheads, device=device, dtype=d_dt, requires_grad=d_requires_grad)
        dt_bias = torch.zeros(nheads, device=device, dtype=bias_dt, requires_grad=True)
        seq_idx = torch.zeros(1, seqlen, device=device, dtype=torch.int32) if has_seq_idx else None
        # Warm Pass-1 no_grad (bf16 states_in when DOT_MODE==0).
        with torch.no_grad():
            mamba2_ssd_chunk_scan(
                x,
                dt,
                A,
                B,
                C,
                chunk_size,
                D=D,
                dt_bias=dt_bias,
                dt_softplus=True,
                seq_idx=seq_idx,
                precision=precision,
            )
        # Warm Pass-2 grad + backward (fp32 states_in, bf16 dchunk_states/dcb_group when DOT_MODE==0).
        out = mamba2_ssd_chunk_scan(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=True,
            seq_idx=seq_idx,
            precision=precision,
        )
        targets = (x, dt, A, B, C, D, dt_bias) if d_requires_grad else (x, dt, A, B, C, dt_bias)
        torch.autograd.grad(out, targets, torch.ones_like(out))
