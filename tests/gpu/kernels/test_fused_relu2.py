#!/usr/bin/env python
"""Fused Triton squared-ReLU (``relu(x)^2``) parity, NaN propagation, zero-recompile across widths and row counts,
and patched ``NemotronHMLP`` integration."""

from __future__ import annotations

import contextlib
import functools
import os

import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import fused_relu2 as fused_relu2_mod
from halo.kernels.fused_relu2 import fused_relu2, relu2_eager, warm_fused_relu2_kernels
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.numerics import max_abs_rel_err

_DTYPE_TOLS = ((torch.float32, 1e-6), (torch.bfloat16, 2e-2), (torch.float16, 5e-3))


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


def check_parity_and_dtypes(device: torch.device) -> None:
    gen = torch.Generator(device=device).manual_seed(42)
    for dtype, tol in _DTYPE_TOLS:
        for shape in ((1, 17), (193, 1856), (2, 129, 3712), (0, 1856)):
            x = torch.randn(shape, generator=gen, device=device, dtype=dtype) * 2.0
            grad = torch.randn(shape, generator=gen, device=device, dtype=dtype)
            x_k = x.detach().clone().requires_grad_(True)
            x_r = x.detach().clone().requires_grad_(True)
            out_k = fused_relu2(x_k)
            assert out_k.dtype == dtype
            out_r = relu2_eager(x_r.float()).to(dtype)
            if x.numel() == 0:
                assert out_k.shape == shape
                continue
            out_k.backward(grad)
            ref_in = x.detach().float().requires_grad_(True)
            relu2_eager(ref_in).backward(grad.float())
            assert max_abs_rel_err(out_k, out_r) <= tol, f"fwd {dtype} {shape}"
            assert max_abs_rel_err(x_k.grad, ref_in.grad.to(dtype)) <= tol, f"bwd {dtype} {shape}"
    # Non-contiguous 2D strided fallback parity (both forward and backward).
    wide = torch.randn(129, 4096, generator=gen, device=device, dtype=torch.bfloat16)
    gwide = torch.randn(129, 4096, generator=gen, device=device, dtype=torch.bfloat16)
    x_nc = wide[:, :1856].detach().requires_grad_(True)
    assert not x_nc.is_contiguous()
    out_nc = fused_relu2(x_nc)
    out_nc.backward(gwide[:, :1856])
    ref_nc = wide[:, :1856].detach().float().requires_grad_(True)
    relu2_eager(ref_nc).backward(gwide[:, :1856].float())
    assert max_abs_rel_err(out_nc, relu2_eager(ref_nc.detach()).to(torch.bfloat16)) <= 2e-2
    assert max_abs_rel_err(x_nc.grad, ref_nc.grad.to(torch.bfloat16)) <= 2e-2


def check_nan_and_special_values(device: torch.device) -> None:
    """NaNs must propagate in both forward and backward (never zeroed by ``x > 0``)."""
    vals = torch.tensor(
        [-float("inf"), -3.0, -0.0, 0.0, 2.5, float("inf"), float("nan")],
        device=device,
        dtype=torch.float32,
    )
    x_k = vals.clone().requires_grad_(True)
    x_r = vals.clone().requires_grad_(True)
    out_k = fused_relu2(x_k)
    out_r = relu2_eager(x_r)
    assert torch.isnan(out_k[-1]) and torch.isnan(out_r[-1])
    assert out_k[0].item() == 0.0 and torch.isinf(out_k[5]) and out_k[5].item() > 0
    assert torch.equal(out_k[:-1], out_r[:-1])

    grad = torch.ones_like(vals)
    out_k.backward(grad)
    out_r.backward(grad)
    assert torch.isnan(x_k.grad[-1]), "backward zeroed NaN input"
    assert x_k.grad[0].item() == 0.0 and x_k.grad[1].item() == 0.0 and x_k.grad[3].item() == 0.0
    assert torch.equal(x_k.grad[1:5], x_r.grad[1:5])


def check_one_compile_serves_all_shapes(device: torch.device) -> None:
    fwd = fused_relu2_mod._relu2_fwd_kernel
    bwd = fused_relu2_mod._relu2_bwd_kernel
    fwd.device_caches.clear()
    bwd.device_caches.clear()
    warm_fused_relu2_kernels(device, torch.bfloat16, 1856)
    warm_fwd = len(fwd.device_caches[device.index][0])
    warm_bwd = len(bwd.device_caches[device.index][0])
    assert warm_fwd == 1 and warm_bwd == 1
    for rows, width in ((1, 1856), (17, 3712), (513, 100), (64, 1025)):
        x = torch.randn(rows, width, device=device, dtype=torch.bfloat16, requires_grad=True)
        out = fused_relu2(x)
        out.backward(torch.ones_like(out))
    assert len(fwd.device_caches[device.index][0]) == warm_fwd, "fwd recompiled across shapes"
    assert len(bwd.device_caches[device.index][0]) == warm_bwd, "bwd recompiled across shapes"


def check_nemotron_h_mlp_patch(device: torch.device) -> None:
    apply_nemotron_h_patches()
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    mlp = nemotron_modeling.NemotronHMLP(cfg).to(device=device, dtype=torch.bfloat16)
    gen = torch.Generator(device=device).manual_seed(7)
    x = torch.randn(2, 65, cfg.hidden_size, generator=gen, device=device, dtype=torch.bfloat16)
    grad = torch.randn_like(x)

    x_fused = x.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), _env("HALO_FUSED_RELU2", "1"):
        y_fused = mlp(x_fused)
    y_fused.backward(grad)
    w_up_fused = mlp.up_proj.weight.grad.detach().clone()
    w_down_fused = mlp.down_proj.weight.grad.detach().clone()

    mlp.zero_grad(set_to_none=True)
    x_eager = x.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), _env("HALO_FUSED_RELU2", "0"):
        y_eager = mlp(x_eager)
    y_eager.backward(grad)
    assert max_abs_rel_err(y_fused, y_eager) <= 2e-2
    assert max_abs_rel_err(x_fused.grad, x_eager.grad) <= 2e-2
    assert max_abs_rel_err(w_up_fused, mlp.up_proj.weight.grad) <= 2e-2
    assert max_abs_rel_err(w_down_fused, mlp.down_proj.weight.grad) <= 2e-2


@gpu_test_main(exact_world_size=1, prefix="fused_relu2", partial_state=False)
def run(ctx) -> dict:
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "parity_and_dtypes", functools.partial(check_parity_and_dtypes, device))
    record_check(checks, "nan_and_special_values", functools.partial(check_nan_and_special_values, device))
    record_check(
        checks, "one_compile_serves_all_shapes", functools.partial(check_one_compile_serves_all_shapes, device)
    )
    record_check(checks, "nemotron_h_mlp_patch", functools.partial(check_nemotron_h_mlp_patch, device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
