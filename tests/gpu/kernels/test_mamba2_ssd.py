#!/usr/bin/env python
"""Pure-Triton Mamba-2 SSD chunk scan and grouped gated RMSNorm parity, packed-document isolation,
zero-recompile warm-up verification, and single-layer Lightning microbenchmark against the eager fp32 body."""

from __future__ import annotations

import contextlib
import functools
import os
import statistics
import time

import torch
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import mamba2_ssd, rms_norm_gated
from halo.kernels.mamba2_ssd import mamba2_ssd_chunk_scan
from halo.kernels.rms_norm_gated import grouped_rms_norm_gated
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches, warm_nemotron_h_mamba_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_SEED = 1234
_FP32_TOL = 2e-5
_TF32_TOL = 1e-2
_BF16_FWD_TOL = 2.5e-2
_BF16_BWD_TOL = 3.5e-2
_CROSSED_FLOOR = 5e-2

_ALL_KERNELS = (
    mamba2_ssd._ssd_chunk_cumsum_fwd_kernel,
    mamba2_ssd._ssd_cb_fwd_kernel,
    mamba2_ssd._ssd_chunk_state_fwd_kernel,
    mamba2_ssd._ssd_state_passing_fwd_kernel,
    mamba2_ssd._ssd_chunk_scan_fwd_kernel,
    mamba2_ssd._ssd_bwd_dstates_kernel,
    mamba2_ssd._ssd_state_passing_bwd_kernel,
    mamba2_ssd._ssd_bwd_dx_ddt_dA_dD_kernel,
    mamba2_ssd._ssd_bwd_dcb_group_kernel,
    mamba2_ssd._ssd_bwd_dC_kernel,
    mamba2_ssd._ssd_bwd_dB_kernel,
    mamba2_ssd._ssd_bwd_ddt_dA_dtbias_kernel,
    rms_norm_gated._grouped_rms_norm_gated_fwd_kernel,
    rms_norm_gated._grouped_rms_norm_gated_bwd_dx_dw_kernel,
    rms_norm_gated._grouped_rms_norm_gated_bwd_dx_kernel,
    rms_norm_gated._grouped_rms_norm_gated_bwd_dw_partial_kernel,
)


@contextlib.contextmanager
def _env(key: str, value: str):
    previous = os.environ.get(key)
    os.environ[key] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _make_ssd_inputs(
    device: torch.device,
    batch: int,
    seqlen: int,
    nheads: int,
    headdim: int,
    ngroups: int,
    dstate: int,
    dtype: torch.dtype,
    *,
    seed: int = _SEED,
    strided: bool = False,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    if strided:
        conv_dim = nheads * headdim + 2 * ngroups * dstate
        conv_out = torch.randn(batch, seqlen, conv_dim, generator=gen, device=device, dtype=dtype) * 0.5
        x_flat, B_flat, C_flat = torch.split(conv_out, [nheads * headdim, ngroups * dstate, ngroups * dstate], dim=-1)
        x = x_flat.view(batch, seqlen, nheads, headdim)
        B = B_flat.view(batch, seqlen, ngroups, dstate)
        C = C_flat.view(batch, seqlen, ngroups, dstate)
        proj = torch.randn(batch, seqlen, nheads + 128, generator=gen, device=device, dtype=dtype)
        dt = proj[..., :nheads] - 2.5
    else:
        x = torch.randn(batch, seqlen, nheads, headdim, generator=gen, device=device, dtype=dtype) * 0.5
        dt = torch.randn(batch, seqlen, nheads, generator=gen, device=device, dtype=dtype) - 2.5
        B = torch.randn(batch, seqlen, ngroups, dstate, generator=gen, device=device, dtype=dtype) * 0.5
        C = torch.randn(batch, seqlen, ngroups, dstate, generator=gen, device=device, dtype=dtype) * 0.5
    A = -0.1 * torch.arange(1, nheads + 1, device=device, dtype=torch.float32) / max(1, nheads // 8)
    D = torch.linspace(0.5, 1.5, nheads, device=device, dtype=dtype)
    dt_bias = torch.linspace(-1.0, 1.0, nheads, device=device, dtype=dtype)
    return x, dt, A, B, C, D, dt_bias


def _seq_idx_from_rows(rows: tuple[tuple[int, ...], ...], device: torch.device) -> torch.Tensor:
    seqs = []
    for lengths in rows:
        seqs.append(
            torch.cat(
                [torch.full((length,), idx, device=device, dtype=torch.int32) for idx, length in enumerate(lengths)]
            )
        )
    return torch.stack(seqs, dim=0)


def _run_eager_ref(
    x,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    *,
    initial_states=None,
    dt_softplus=True,
    dt_limit=(0.0, float("inf")),
    return_final_states=False,
    seq_idx=None,
):
    tensors = [
        t.detach().clone().requires_grad_(True) if t is not None else None
        for t in (x, dt, A, B, C, D, dt_bias, initial_states)
    ]
    x_r, dt_r, A_r, B_r, C_r, D_r, bias_r, init_r = tensors
    with _env("HALO_MAMBA2_KERNELS", "0"):
        out = nemotron_h._document_chunk_scan(
            x_r,
            dt_r,
            A_r,
            B_r,
            C_r,
            chunk_size,
            D_r,
            bias_r,
            init_r,
            dt_softplus,
            dt_limit,
            return_final_states,
            seq_idx=seq_idx,
        )
    if return_final_states:
        y, final = out
        loss = y.float().pow(2).sum() + 0.5 * final.float().pow(2).sum()
    else:
        y, final = out, None
        loss = y.float().pow(2).sum()
    live = [t for t in tensors if t is not None]
    grads_live = torch.autograd.grad(loss, live)
    it = iter(grads_live)
    grads = [next(it) if t is not None else None for t in tensors]
    return y.detach(), (final.detach() if final is not None else None), grads


def _run_triton(
    x,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    *,
    initial_states=None,
    dt_softplus=True,
    dt_limit=(0.0, float("inf")),
    return_final_states=False,
    seq_idx=None,
    precision="auto",
):
    tensors = [
        t.detach().clone().requires_grad_(True) if t is not None else None
        for t in (x, dt, A, B, C, D, dt_bias, initial_states)
    ]
    x_t, dt_t, A_t, B_t, C_t, D_t, bias_t, init_t = tensors
    out = mamba2_ssd_chunk_scan(
        x_t,
        dt_t,
        A_t,
        B_t,
        C_t,
        chunk_size,
        D=D_t,
        dt_bias=bias_t,
        initial_states=init_t,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        return_final_states=return_final_states,
        seq_idx=seq_idx,
        precision=precision,
    )
    if return_final_states:
        y, final = out
        loss = y.float().pow(2).sum() + 0.5 * final.float().pow(2).sum()
    else:
        y, final = out, None
        loss = y.float().pow(2).sum()
    live = [t for t in tensors if t is not None]
    grads_live = torch.autograd.grad(loss, live)
    it = iter(grads_live)
    grads = [next(it) if t is not None else None for t in tensors]
    return y.detach(), (final.detach() if final is not None else None), grads


def _assert_ssd_close(ref, cand, fwd_tol: float, bwd_tol: float, label: str) -> None:
    names = ("x", "dt", "A", "B", "C", "D", "dt_bias", "initial_states")
    ref_y, ref_f, ref_g = ref
    cand_y, cand_f, cand_g = cand
    err_y = fro_rel_err(cand_y, ref_y)
    assert err_y <= fwd_tol, f"{label} y: {err_y:.3e} > {fwd_tol:.3e}"
    if ref_f is not None:
        err_f = fro_rel_err(cand_f, ref_f)
        assert err_f <= fwd_tol, f"{label} final_state: {err_f:.3e} > {fwd_tol:.3e}"
    for name, g_c, g_r in zip(names, cand_g, ref_g, strict=True):
        if g_r is None:
            continue
        if g_r.float().norm().item() == 0.0:
            err = g_c.float().abs().max().item()
            assert err <= bwd_tol, f"{label} d{name} (zero ref): {err:.3e} > {bwd_tol:.3e}"
            continue
        err = fro_rel_err(g_c, g_r)
        assert err <= bwd_tol, f"{label} d{name}: {err:.3e} > {bwd_tol:.3e}"


def check_ssd_fp32_grid(device: torch.device) -> None:
    shapes = (
        (1, 1, 16, 64, 4, 64, 128),
        (1, 7, 16, 64, 4, 64, 128),
        (1, 128, 16, 64, 4, 64, 128),
        (1, 129, 16, 64, 4, 64, 128),
        (2, 300, 16, 64, 4, 64, 128),
        (1, 260, 64, 64, 8, 128, 128),
    )
    for batch, seqlen, nheads, headdim, ngroups, dstate, chunk_size in shapes:
        args = _make_ssd_inputs(device, batch, seqlen, nheads, headdim, ngroups, dstate, torch.float32)
        ref = _run_eager_ref(*args[:5], chunk_size, args[5], args[6])
        cand = _run_triton(*args[:5], chunk_size, args[5], args[6], precision="auto")
        _assert_ssd_close(ref, cand, _FP32_TOL, _FP32_TOL, f"fp32[B={batch},L={seqlen},H={nheads}]")


def check_ssd_initial_and_final_states(device: torch.device) -> None:
    for seqlen in (200, 256):
        args = _make_ssd_inputs(device, 2, seqlen, 16, 64, 4, 64, torch.float32, seed=_SEED + seqlen)
        gen = torch.Generator(device=device).manual_seed(_SEED + 99)
        init = torch.randn(2, 16, 64, 64, generator=gen, device=device, dtype=torch.float32) * 0.2
        ref = _run_eager_ref(*args[:5], 128, args[5], args[6], initial_states=init, return_final_states=True)
        cand = _run_triton(
            *args[:5], 128, args[5], args[6], initial_states=init, return_final_states=True, precision="ieee"
        )
        _assert_ssd_close(ref, cand, _FP32_TOL, _FP32_TOL, f"states[L={seqlen}]")


def check_ssd_options(device: torch.device) -> None:
    args = _make_ssd_inputs(device, 2, 190, 16, 64, 4, 64, torch.float32, seed=_SEED + 7)
    x, dt, A, B, C, D, dt_bias = args
    # D=None, dt_bias=None, dt_softplus=False, finite dt_limit against eager reference.
    dt_pos = dt.abs() + 0.02
    ref_x = x.detach().clone().requires_grad_(True)
    ref_dt = dt_pos.detach().clone().requires_grad_(True)
    ref_A = A.detach().clone().requires_grad_(True)
    ref_B = B.detach().clone().requires_grad_(True)
    ref_C = C.detach().clone().requires_grad_(True)
    zero_D = torch.zeros_like(D)
    zero_bias = torch.zeros_like(dt_bias)
    ref_out, _ = nemotron_h._grouped_chunk_scan(
        ref_x, ref_dt, ref_A, ref_B, ref_C, 128, zero_D, zero_bias, None, False, (0.05, 0.5)
    )
    ref_grads = torch.autograd.grad(ref_out.pow(2).sum(), (ref_x, ref_dt, ref_A, ref_B, ref_C))

    cand = _run_triton(x, dt_pos, A, B, C, 128, None, None, dt_softplus=False, dt_limit=(0.05, 0.5), precision="ieee")
    assert fro_rel_err(cand[0], ref_out.detach()) <= _FP32_TOL
    for idx, g_r in enumerate(ref_grads):
        assert fro_rel_err(cand[2][idx], g_r) <= _FP32_TOL, f"opt grad {idx}"

    # Verify precision modes on bf16/fp16 inputs.
    for dtype, precision, tol in (
        (torch.bfloat16, "bf16", _BF16_BWD_TOL),
        (torch.bfloat16, "tf32", _TF32_TOL),
        (torch.float16, "fp16", _TF32_TOL),
    ):
        a_lp = _make_ssd_inputs(device, 1, 256, 16, 64, 4, 64, dtype, seed=_SEED + 11)
        ref_lp = _run_eager_ref(*a_lp[:5], 128, a_lp[5], a_lp[6])
        cand_lp = _run_triton(*a_lp[:5], 128, a_lp[5], a_lp[6], precision=precision)
        _assert_ssd_close(ref_lp, cand_lp, tol, tol, f"prec[{dtype},{precision}]")


def check_ssd_seq_idx_isolation(device: torch.device) -> None:
    patterns = (
        ("mixed_with_1tok", ((1, 200, 1, 128, 3, 255),)),
        ("aligned_and_mid", ((128, 128, 64, 192, 128),)),
        ("multi_row_batch", ((1, 127, 172), (300,), (50, 78, 1, 171))),
    )
    for label, rows in patterns:
        batch, seqlen = len(rows), sum(rows[0])
        seq_idx = _seq_idx_from_rows(rows, device)
        args = _make_ssd_inputs(
            device,
            batch,
            seqlen,
            16,
            64,
            4,
            64,
            torch.float32,
            seed=_SEED + seqlen,
            strided=(label == "mixed_with_1tok"),
        )
        ref = _run_eager_ref(*args[:5], 128, args[5], args[6], seq_idx=seq_idx)
        cand = _run_triton(*args[:5], 128, args[5], args[6], seq_idx=seq_idx, precision="ieee")
        _assert_ssd_close(ref, cand, _FP32_TOL, _FP32_TOL, f"seq_idx[{label}]")
        whole = _run_triton(*args[:5], 128, args[5], args[6], seq_idx=None, precision="ieee")
        assert max_abs_rel_err(whole[0], ref[0]) >= _CROSSED_FLOOR, f"{label}: whole-row control too close"


def check_ssd_bf16_lightning_shape(device: torch.device) -> None:
    args = _make_ssd_inputs(device, 1, 1024, 64, 64, 8, 128, torch.bfloat16, seed=_SEED + 31, strided=True)
    seq_idx = _seq_idx_from_rows(((256, 129, 511, 128),), device)
    ref = _run_eager_ref(*args[:5], 128, args[5], args[6], seq_idx=seq_idx)
    bf16_a = _run_triton(*args[:5], 128, args[5], args[6], seq_idx=seq_idx, precision="bf16")
    bf16_b = _run_triton(*args[:5], 128, args[5], args[6], seq_idx=seq_idx, precision="bf16")
    tf32 = _run_triton(*args[:5], 128, args[5], args[6], seq_idx=seq_idx, precision="tf32")
    _assert_ssd_close(ref, bf16_a, _BF16_FWD_TOL, _BF16_BWD_TOL, "lightning_bf16")
    _assert_ssd_close(ref, tf32, _TF32_TOL, _TF32_TOL, "lightning_tf32")
    assert torch.equal(bf16_a[0], bf16_b[0]), "forward not bitwise repeatable"
    for idx, (ga, gb) in enumerate(zip(bf16_a[2], bf16_b[2], strict=True)):
        if ga is not None:
            assert torch.equal(ga, gb), f"grad[{idx}] not bitwise repeatable"


def check_grouped_rms_norm_gated(device: torch.device) -> None:
    cases = (
        ("lightning_single_pass", 4096, 512, 193, torch.float32, torch.bfloat16, torch.bfloat16, True, True),
        ("super_single_pass", 8192, 1024, 65, torch.bfloat16, torch.bfloat16, torch.bfloat16, True, True),
        ("multi_pass_2048", 4096, 2048, 33, torch.float32, torch.float32, torch.float32, True, True),
        ("no_gate_frozen_w", 4096, 512, 17, torch.bfloat16, None, torch.bfloat16, False, False),
        ("one_row", 4096, 512, 1, torch.float32, torch.bfloat16, torch.bfloat16, True, True),
    )
    for label, hidden, group_size, rows, x_dtype, g_dtype, w_dtype, has_gate, train_w in cases:
        gen = torch.Generator(device=device).manual_seed(_SEED + rows)
        x = torch.randn(1, rows, hidden, generator=gen, device=device, dtype=x_dtype)
        if has_gate:
            proj = torch.randn(1, rows, hidden + 512, generator=gen, device=device, dtype=g_dtype)
            gate = proj[..., :hidden]
        else:
            gate = None
        norm = nemotron_modeling.NemotronHRMSNormGated(hidden, group_size=group_size, eps=1e-5).to(
            device=device, dtype=w_dtype
        )
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
        norm.weight.requires_grad_(train_w)
        cot = torch.randn(1, rows, hidden, generator=gen, device=device, dtype=torch.promote_types(x_dtype, w_dtype))

        def run_norm(use_kernel: bool):
            x_in = x.detach().clone().requires_grad_(True)
            g_in = gate.detach().clone().requires_grad_(True) if has_gate else None
            w_in = norm.weight.detach().clone().requires_grad_(train_w)
            if use_kernel:
                out = grouped_rms_norm_gated(x_in, g_in, w_in, group_size, 1e-5)
            else:
                # Reference matching transformers NemotronHRMSNormGated.forward.
                x_f = x_in.float()
                if g_in is not None:
                    x_f = x_f * torch.nn.functional.silu(g_in.float())
                grouped = x_f.view(*x_in.shape[:-1], hidden // group_size, group_size)
                var = grouped.pow(2).mean(-1, keepdim=True)
                normed = (grouped * torch.rsqrt(var + 1e-5)).view_as(x_in)
                if x_in.dtype != torch.float32:
                    normed = normed.to(x_in.dtype)
                out = w_in * normed
            targets = [t for t in (x_in, g_in, w_in if train_w else None) if t is not None]
            grads = torch.autograd.grad(out, targets, cot.to(out.dtype))
            return out.detach(), grads

        ref_out, ref_grads = run_norm(False)
        k_out, k_grads = run_norm(True)
        k_out2, k_grads2 = run_norm(True)
        tol = _FP32_TOL if x_dtype == torch.float32 and w_dtype == torch.float32 else 5e-3
        assert fro_rel_err(k_out, ref_out) <= tol, f"{label} out: {fro_rel_err(k_out, ref_out):.3e}"
        for idx, (g_k, g_r) in enumerate(zip(k_grads, ref_grads, strict=True)):
            assert fro_rel_err(g_k, g_r) <= tol, f"{label} grad[{idx}]: {fro_rel_err(g_k, g_r):.3e}"
        assert torch.equal(k_out, k_out2), f"{label} norm forward not bitwise repeatable"
        for idx, (g1, g2) in enumerate(zip(k_grads, k_grads2, strict=True)):
            assert torch.equal(g1, g2), f"{label} norm grad[{idx}] not bitwise repeatable"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _ALL_KERNELS)


def _clear_caches() -> None:
    for fn in _ALL_KERNELS:
        fn.device_caches.clear()


def check_no_compile_after_warmup(device: torch.device) -> None:
    apply_nemotron_h_patches()
    for frozen_d in (False, True):
        torch.manual_seed(_SEED)
        model = (
            NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG))
            .to(device=device, dtype=torch.bfloat16)
            .train()
        )
        if frozen_d:
            for mod in model.modules():
                if isinstance(mod, nemotron_modeling.NemotronHMamba2Mixer):
                    mod.D.requires_grad_(False)
                    mod.norm.weight.requires_grad_(False)
        _clear_caches()
        assert _compiled_binaries() == 0
        with _env("HALO_MAMBA2_KERNELS", "1"):
            warm_nemotron_h_mamba_kernels(model)
        warm = _compiled_binaries()
        assert warm > 0, f"frozen_d={frozen_d}: warmup compiled nothing"
        for batch, seqlen, packed in ((1, 1, False), (1, 37, True), (1, 128, False), (2, 129, True), (2, 256, False)):
            ids = torch.randint(4, 64, (batch, seqlen), device=device)
            kwargs = {}
            if packed and seqlen > 2:
                half = seqlen // 2
                kwargs["seq_idx"] = _seq_idx_from_rows(((half, seqlen - half),) * batch, device)
            model.zero_grad(set_to_none=True)
            with _env("HALO_MAMBA2_KERNELS", "1"):
                loss = model(input_ids=ids, labels=ids, use_cache=False, **kwargs).loss
                loss.backward()
        after = _compiled_binaries()
        assert after == warm, f"frozen_d={frozen_d}: {after - warm} Triton binaries compiled after warmup"


def _bench_lightning_scan_and_norm(device: torch.device) -> dict[str, float]:
    seqlen = 8192
    args = _make_ssd_inputs(device, 1, seqlen, 64, 64, 8, 128, torch.bfloat16, seed=_SEED + 77, strided=True)
    x, dt, A, B, C, D, dt_bias = args
    gen = torch.Generator(device=device).manual_seed(_SEED + 78)
    gate = torch.randn(1, seqlen, 4096, generator=gen, device=device, dtype=torch.bfloat16)
    weight = torch.ones(4096, device=device, dtype=torch.bfloat16)

    metrics: dict[str, float] = {}
    for label, enabled, precision in (
        ("eager_fp32", "0", "auto"),
        ("triton_bf16", "1", "bf16"),
        ("triton_tf32", "1", "tf32"),
    ):
        times = []
        peak_mib = 0.0
        for step in range(6):
            torch.cuda.synchronize()
            if step == 1:
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            x_i = x.detach().clone().requires_grad_(True)
            dt_i = dt.detach().clone().requires_grad_(True)
            A_i = A.detach().clone().requires_grad_(True)
            B_i = B.detach().clone().requires_grad_(True)
            C_i = C.detach().clone().requires_grad_(True)
            D_i = D.detach().clone().requires_grad_(True)
            b_i = dt_bias.detach().clone().requires_grad_(True)
            g_i = gate.detach().clone().requires_grad_(True)
            w_i = weight.detach().clone().requires_grad_(True)
            with _env("HALO_MAMBA2_KERNELS", enabled), _env("HALO_MAMBA2_PRECISION", precision):
                y = nemotron_h._document_chunk_scan(
                    x_i, dt_i, A_i, B_i, C_i, 128, D_i, b_i, None, True, (0.0, float("inf")), False
                )
                y_flat = y.reshape(1, seqlen, 4096)
                if enabled == "1":
                    out = grouped_rms_norm_gated(y_flat, g_i, w_i, 512, 1e-5)
                else:
                    u = y_flat.float() * torch.nn.functional.silu(g_i.float())
                    u_g = u.view(1, seqlen, 8, 512)
                    out = w_i * (u_g * torch.rsqrt(u_g.pow(2).mean(-1, keepdim=True) + 1e-5)).view_as(y_flat)
                out.float().pow(2).mean().backward()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1e3
            if step >= 1:
                times.append(dt_ms)
                peak_mib = max(peak_mib, torch.cuda.max_memory_allocated(device) / 2**20)
        med = statistics.median(times)
        metrics[f"{label}_ms"] = round(med, 3)
        metrics[f"{label}_peak_mib"] = round(peak_mib, 1)
        log(f"  bench {label} (S={seqlen}): {med:.2f} ms, peak {peak_mib:.1f} MiB")
    metrics["speedup_bf16_x"] = round(metrics["eager_fp32_ms"] / metrics["triton_bf16_ms"], 2)
    metrics["speedup_tf32_x"] = round(metrics["eager_fp32_ms"] / metrics["triton_tf32_ms"], 2)
    return metrics


def check_ssd_extreme_decay_no_cancellation(device: torch.device) -> None:
    """Pretrained Nemotron-H layers hold fast-decay heads (A down to -22k) and large D (up to 26); strict lower-triangle
    ddA backward must never amplify diagonal or BF16 skip-subtraction rounding into A_log/dt/dt_bias gradients."""
    x, dt, _, B, C, _, _ = _make_ssd_inputs(device, 1, 512, 64, 64, 8, 128, torch.bfloat16, seed=_SEED + 91)
    A_log = torch.linspace(-5.0, 10.0, 64, device=device, dtype=torch.bfloat16)
    D = torch.linspace(-1.0, 26.0, 64, device=device, dtype=torch.bfloat16)
    dt_bias = torch.linspace(-10.0, 10.0, 64, device=device, dtype=torch.bfloat16)
    gen = torch.Generator(device=device).manual_seed(_SEED + 92)
    grad_out = torch.randn(x.shape, generator=gen, device=device, dtype=torch.bfloat16) * 0.05

    def _run(use_triton: bool, precision: str = "tf32"):
        x_i = x.detach().clone().requires_grad_(True)
        dt_i = dt.detach().clone().requires_grad_(True)
        a_log_i = A_log.detach().clone().requires_grad_(True)
        b_i = B.detach().clone().requires_grad_(True)
        c_i = C.detach().clone().requires_grad_(True)
        d_i = D.detach().clone().requires_grad_(True)
        bias_i = dt_bias.detach().clone().requires_grad_(True)
        A_i = -torch.exp(a_log_i.float())
        if use_triton:
            y = mamba2_ssd_chunk_scan(
                x_i, dt_i, A_i, b_i, c_i, 128, D=d_i, dt_bias=bias_i, dt_softplus=True, precision=precision
            )
        else:
            y, _ = nemotron_h._grouped_chunk_scan(
                x_i, dt_i, A_i, b_i, c_i, 128, d_i, bias_i, None, True, (0.0, float("inf"))
            )
        (y.float() * grad_out.float()).sum().backward()
        return {
            "x": x_i.grad,
            "dt": dt_i.grad,
            "A_log": a_log_i.grad,
            "B": b_i.grad,
            "C": c_i.grad,
            "D": d_i.grad,
            "dt_bias": bias_i.grad,
        }

    ref = _run(False)
    for precision, tol in (("tf32", 1.5e-2), ("bf16", 2.5e-2)):
        got = _run(True, precision)
        for name, ref_g in ref.items():
            err = fro_rel_err(got[name], ref_g)
            assert err <= tol, f"extreme_decay/{precision} {name}: {err:.3e} > {tol:.3e}"


def check_ssd_head_tiling_and_tail_chunks(device: torch.device) -> None:
    """Cover H_TILE=1 (odd heads_per_group) and H_TILE=2 (even) across partial tail chunks (seqlen % chunk_size != 0),
    reusing NaN-poisoned allocator blocks to prove torch.empty ddA partials never read uninitialized tiles, plus
    no_grad strided-gate execution in grouped_rms_norm_gated."""
    # Poison cached allocator blocks with NaNs so any unmasked read from torch.empty partials immediately surfaces.
    poison = torch.full((4 * 1024 * 1024,), float("nan"), device=device, dtype=torch.float32)
    del poison

    cases = (
        ("htile1_hpg1_tail1", 2, 129, 8, 64, 8, 64, 128),
        ("htile1_hpg3_tail72", 2, 200, 12, 64, 4, 64, 128),
        ("htile2_hpg4_tail1", 2, 129, 16, 64, 4, 64, 128),
        ("htile2_hpg4_tail72", 2, 200, 16, 64, 4, 128, 128),
    )
    for label, batch, seqlen, nheads, headdim, ngroups, dstate, chunk_size in cases:
        args = _make_ssd_inputs(
            device,
            batch,
            seqlen,
            nheads,
            headdim,
            ngroups,
            dstate,
            torch.float32,
            seed=_SEED + seqlen + nheads,
            strided=True,
        )
        seq_idx = _seq_idx_from_rows(((65, seqlen - 65), (seqlen,)), device)
        ref = _run_eager_ref(*args[:5], chunk_size, args[5], args[6], seq_idx=seq_idx)
        cand = _run_triton(*args[:5], chunk_size, args[5], args[6], seq_idx=seq_idx, precision="ieee")
        _assert_ssd_close(ref, cand, _FP32_TOL, _FP32_TOL, label)

    # Verify no_grad strided-gate norm path (skips contiguous copy on GC pass 1 / eval) matches contiguous reference.
    gen = torch.Generator(device=device).manual_seed(_SEED + 101)
    x = torch.randn(1, 137, 4096, generator=gen, device=device, dtype=torch.bfloat16)
    proj = torch.randn(1, 137, 10304, generator=gen, device=device, dtype=torch.bfloat16)
    gate_strided = proj[..., :4096]
    weight = torch.linspace(0.5, 1.5, 4096, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        out_strided = grouped_rms_norm_gated(x, gate_strided, weight, 512, 1e-5)
        out_contig = grouped_rms_norm_gated(x, gate_strided.contiguous(), weight, 512, 1e-5)
    assert torch.equal(out_strided, out_contig), "no_grad strided gate diverged from contiguous gate"


@gpu_test_main(exact_world_size=1, prefix="mamba2_ssd", partial_state=False)
def run(ctx) -> dict:
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "ssd_fp32_grid", functools.partial(check_ssd_fp32_grid, device))
    record_check(checks, "ssd_initial_and_final_states", functools.partial(check_ssd_initial_and_final_states, device))
    record_check(checks, "ssd_options", functools.partial(check_ssd_options, device))
    record_check(checks, "ssd_seq_idx_isolation", functools.partial(check_ssd_seq_idx_isolation, device))
    record_check(checks, "ssd_bf16_lightning_shape", functools.partial(check_ssd_bf16_lightning_shape, device))
    record_check(
        checks, "ssd_extreme_decay_no_cancellation", functools.partial(check_ssd_extreme_decay_no_cancellation, device)
    )
    record_check(
        checks, "ssd_head_tiling_and_tail_chunks", functools.partial(check_ssd_head_tiling_and_tail_chunks, device)
    )
    record_check(checks, "grouped_rms_norm_gated", functools.partial(check_grouped_rms_norm_gated, device))
    record_check(checks, "no_compile_after_warmup", functools.partial(check_no_compile_after_warmup, device))
    metrics = _bench_lightning_scan_and_norm(device)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
