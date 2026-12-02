#!/usr/bin/env python
"""Single-pass Triton Gemma-mode RMSNorm parity, warmup zero-recompile check, and Lightning microbenchmark."""

from __future__ import annotations

import functools
import statistics

import torch
import torch.nn.functional as F

from halo.kernels import fused_rms_norm
from halo.kernels.fused_rms_norm import fused_rms_norm_gemma, warm_fused_rms_norm_gemma_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 1234
_ALL_KERNELS = (
    fused_rms_norm._rms_norm_gemma_fwd_kernel,
    fused_rms_norm._rms_norm_gemma_bwd_dx_dw_kernel,
)


def check_parity_shapes(device: torch.device) -> None:
    shapes = (
        (1, 1, 2688),
        (1, 37, 2688),
        (2, 129, 2688),
        (1, 8192, 2688),
        (1, 32768, 2688),
        (3, 65, 64),
        (2, 19, 4096),
    )
    for b, s, h in shapes:
        gen = torch.Generator(device=device).manual_seed(_SEED + b + s + h)
        x = torch.randn((b, s, h), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        w = torch.randn((h,), generator=gen, device=device, dtype=torch.bfloat16) + 1.0
        g = torch.randn((b, s, h), generator=gen, device=device, dtype=torch.bfloat16) * 0.5

        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        out_ref = F.rms_norm(x_ref, (h,), w_ref, 1e-5)
        out_ref.backward(g)

        x_k = x.detach().clone().requires_grad_(True)
        w_k = w.detach().clone().requires_grad_(True)
        out_k = fused_rms_norm_gemma(x_k, w_k, 1e-5)
        out_k.backward(g)

        err_out = fro_rel_err(out_k, out_ref)
        err_dx = fro_rel_err(x_k.grad, x_ref.grad)
        err_dw = fro_rel_err(w_k.grad, w_ref.grad)
        assert err_out <= 5e-3, f"[{b},{s},{h}] out err {err_out:.3e}"
        assert err_dx <= 5e-3, f"[{b},{s},{h}] dx err {err_dx:.3e}"
        assert err_dw <= 5e-3, f"[{b},{s},{h}] dw err {err_dw:.3e}"


def check_frozen_and_fallback(device: torch.device) -> None:
    x = torch.randn((1, 64, 2688), device=device, dtype=torch.bfloat16, requires_grad=True)
    w_frozen = torch.ones((2688,), device=device, dtype=torch.bfloat16, requires_grad=False)
    out = fused_rms_norm_gemma(x, w_frozen, 1e-5)
    out.sum().backward()
    assert x.grad is not None and w_frozen.grad is None

    # FP32 input falls back cleanly to F.rms_norm.
    x_fp32 = x.detach().float().requires_grad_(True)
    w_fp32 = torch.ones((2688,), device=device, dtype=torch.float32, requires_grad=True)
    out_fp32 = fused_rms_norm_gemma(x_fp32, w_fp32, 1e-5)
    out_fp32.sum().backward()
    assert out_fp32.dtype == torch.float32 and x_fp32.grad is not None and w_fp32.grad is not None


def _compiled_binaries() -> int:
    dev = torch.cuda.current_device()
    return sum(len(fn.device_caches[dev][0]) for fn in _ALL_KERNELS)


def check_no_compile_after_warmup(device: torch.device) -> None:
    for fn in _ALL_KERNELS:
        fn.device_caches.clear()
    assert _compiled_binaries() == 0
    warm_fused_rms_norm_gemma_kernels(device, torch.bfloat16, 2688, 1e-5, weight_requires_grad=True)
    warm = _compiled_binaries()
    assert warm == 2, f"expected 2 compiled kernels after warmup, got {warm}"
    w = torch.ones((2688,), device=device, dtype=torch.bfloat16, requires_grad=True)
    for b, s in ((1, 1), (1, 37), (1, 1024), (2, 257), (1, 8192), (1, 32768)):
        x = torch.randn((b, s, 2688), device=device, dtype=torch.bfloat16, requires_grad=True)
        out = fused_rms_norm_gemma(x, w, 1e-5)
        torch.autograd.grad(out.sum(), (x, w))
    after = _compiled_binaries()
    assert after == warm, f"{after - warm} rms_norm kernels compiled after warmup"


def _bench(device: torch.device) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for seqlen in (8192, 32768):
        x = torch.randn((1, seqlen, 2688), device=device, dtype=torch.bfloat16)
        w = torch.ones((2688,), device=device, dtype=torch.bfloat16)
        g = torch.randn((1, seqlen, 2688), device=device, dtype=torch.bfloat16)
        for label, use_fused in (("native", False), ("fused", True)):
            xi = x.detach().clone().requires_grad_(True)
            wi = w.detach().clone().requires_grad_(True)
            for _ in range(3):
                xi.grad = wi.grad = None
                out = fused_rms_norm_gemma(xi, wi, 1e-5) if use_fused else F.rms_norm(xi, (2688,), wi, 1e-5)
                out.backward(g)
            torch.cuda.synchronize()
            times = []
            for _ in range(15):
                xi.grad = wi.grad = None
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                out = fused_rms_norm_gemma(xi, wi, 1e-5) if use_fused else F.rms_norm(xi, (2688,), wi, 1e-5)
                out.backward(g)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
            med = statistics.median(times)
            metrics[f"{label}_{seqlen}_ms"] = round(med, 3)
            log(f"  rms_norm {label} S={seqlen}: {med:.3f} ms (53L={med * 53:.1f} ms)")
        metrics[f"speedup_{seqlen}_x"] = round(metrics[f"native_{seqlen}_ms"] / metrics[f"fused_{seqlen}_ms"], 2)
    return metrics


@gpu_test_main(exact_world_size=1, prefix="fused_rms_norm", partial_state=False)
def run(ctx) -> dict:
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "parity_shapes", functools.partial(check_parity_shapes, device))
    record_check(checks, "frozen_and_fallback", functools.partial(check_frozen_and_fallback, device))
    record_check(checks, "no_compile_after_warmup", functools.partial(check_no_compile_after_warmup, device))
    metrics = _bench(device)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
