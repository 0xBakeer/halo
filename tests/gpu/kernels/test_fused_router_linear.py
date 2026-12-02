#!/usr/bin/env python
"""Fused BF16-input -> FP32-output router linear parity, warmup zero-recompile check, and Lightning microbenchmark."""

from __future__ import annotations

import functools
import statistics

import torch
import torch.nn.functional as F

from halo.kernels import fused_router_linear
from halo.kernels.fused_router_linear import fused_bf16_linear_fp32_out, warm_fused_router_linear_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 1234
_ALL_KERNELS = (
    fused_router_linear._bf16_linear_fp32_out_fwd_kernel,
    fused_router_linear._fp32_bf16_linear_bwd_dx_kernel,
    fused_router_linear._fp32_bf16_linear_bwd_dw_kernel,
)


def check_parity_shapes(device: torch.device) -> None:
    shapes = (
        (1, 2688, 128),
        (37, 2688, 128),
        (1024, 2688, 128),
        (8192, 2688, 128),
        (32768, 2688, 128),
        (129, 512, 8),
        (257, 1536, 64),
    )
    for M, K, N in shapes:
        gen = torch.Generator(device=device).manual_seed(_SEED + M + N)
        x = torch.randn((M, K), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        w = torch.randn((N, K), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
        # Sparse top-k-like upstream gradient matching real MoE router backward.
        g = torch.randn((M, N), generator=gen, device=device, dtype=torch.float32) * 0.05
        mask = torch.zeros_like(g)
        topk = torch.topk(torch.rand((M, N), generator=gen, device=device), k=min(6, N), dim=-1).indices
        mask.scatter_(1, topk, 1.0)
        g = g * mask

        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=False):
            out_ref = F.linear(x_ref.float(), w_ref.float())
        out_ref.backward(g)

        x_k = x.detach().clone().requires_grad_(True)
        w_k = w.detach().clone().requires_grad_(True)
        out_k = fused_bf16_linear_fp32_out(x_k, w_k)
        out_k.backward(g)

        assert out_k.dtype == torch.float32
        assert x_k.grad.dtype == torch.bfloat16
        assert w_k.grad.dtype == torch.bfloat16

        err_out = fro_rel_err(out_k, out_ref)
        err_dx = fro_rel_err(x_k.grad, x_ref.grad)
        err_dw = fro_rel_err(w_k.grad, w_ref.grad)
        assert err_out <= 1e-4, f"[{M},{K},{N}] out err {err_out:.3e}"
        assert err_dx <= 5e-3, f"[{M},{K},{N}] dx err {err_dx:.3e}"
        assert err_dw <= 5e-3, f"[{M},{K},{N}] dw err {err_dw:.3e}"


def check_frozen_and_fallback(device: torch.device) -> None:
    x = torch.randn((64, 2688), device=device, dtype=torch.bfloat16, requires_grad=True)
    w_frozen = torch.randn((128, 2688), device=device, dtype=torch.bfloat16, requires_grad=False)
    out = fused_bf16_linear_fp32_out(x, w_frozen)
    out.sum().backward()
    assert x.grad is not None and w_frozen.grad is None

    # FP32 router weight must fall back cleanly to eager FP32.
    w_fp32 = torch.randn((128, 2688), device=device, dtype=torch.float32, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    out_fp32 = fused_bf16_linear_fp32_out(x2, w_fp32)
    out_fp32.sum().backward()
    assert out_fp32.dtype == torch.float32 and x2.grad is not None and w_fp32.grad is not None


def _compiled_binaries() -> int:
    dev = torch.cuda.current_device()
    return sum(len(fn.device_caches[dev][0]) for fn in _ALL_KERNELS)


def check_no_compile_after_warmup(device: torch.device) -> None:
    for fn in _ALL_KERNELS:
        fn.device_caches.clear()
    assert _compiled_binaries() == 0
    warm_fused_router_linear_kernels(device, 2688, 128)
    warm = _compiled_binaries()
    assert warm == 3, f"expected 3 compiled kernels after warmup, got {warm}"
    w = torch.randn((128, 2688), device=device, dtype=torch.bfloat16, requires_grad=True)
    for M in (1, 37, 1024, 8192, 32768):
        x = torch.randn((M, 2688), device=device, dtype=torch.bfloat16, requires_grad=True)
        out = fused_bf16_linear_fp32_out(x, w)
        torch.autograd.grad(out.sum(), (x, w))
    after = _compiled_binaries()
    assert after == warm, f"{after - warm} router linear kernels compiled after warmup"


def _bench(device: torch.device) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for M in (8192, 32768):
        x = torch.randn((M, 2688), device=device, dtype=torch.bfloat16)
        w = torch.randn((128, 2688), device=device, dtype=torch.bfloat16)
        g = torch.randn((M, 128), device=device, dtype=torch.float32)
        for label, use_fused in (("eager", False), ("fused", True)):
            xi = x.detach().clone().requires_grad_(True)
            wi = w.detach().clone().requires_grad_(True)
            for _ in range(3):
                xi.grad = None
                wi.grad = None
                if use_fused:
                    out = fused_bf16_linear_fp32_out(xi, wi)
                else:
                    with torch.amp.autocast("cuda", enabled=False):
                        out = F.linear(xi.float(), wi.float())
                out.backward(g)
            torch.cuda.synchronize()
            times = []
            for _ in range(10):
                xi.grad = None
                wi.grad = None
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                if use_fused:
                    out = fused_bf16_linear_fp32_out(xi, wi)
                else:
                    with torch.amp.autocast("cuda", enabled=False):
                        out = F.linear(xi.float(), wi.float())
                out.backward(g)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
            med = statistics.median(times)
            metrics[f"{label}_{M}_ms"] = round(med, 3)
            log(f"  router linear {label} M={M}: {med:.3f} ms")
        metrics[f"speedup_{M}_x"] = round(metrics[f"eager_{M}_ms"] / metrics[f"fused_{M}_ms"], 2)
    return metrics


@gpu_test_main(exact_world_size=1, prefix="fused_router_linear", partial_state=False)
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
