"""Dead-tail recompute elision for reentrant activation checkpointing.

During a reentrant checkpoint's backward pass, ``CheckpointFunction.backward`` re-runs the block's forward purely to
rebuild the autograd graph and immediately feeds the block's output into ``torch.autograd.backward`` without ever
reading its values. Because a trailing linear projection ``y = x @ W^T + b`` and residual addition ``r + y`` do not
depend on their forward output values in backward, skipping those dead forward kernels yields bit-identical gradients
at zero extra VRAM.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from halo.env import env_flag
from halo.models.gradient_checkpointing import active_recompute_scope

_TAIL_SKIP_ATTR = "_halo_dead_recompute_tail_skip"
_FSDP_HOOK_MODULE_PREFIXES = ("torch.distributed.fsdp.", "halo.distributed.fsdp")
_ZERO_SCALARS: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def dead_recompute_skip_enabled() -> bool:
    """Read per call so tests and A/B runs can toggle ``HALO_DEAD_RECOMPUTE_SKIP`` without reinstalling."""
    return env_flag("HALO_DEAD_RECOMPUTE_SKIP", True)


def _zero_scalar(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cached 1-element zero tensor per ``(device, dtype)`` so skipped forward views launch zero memset kernels."""
    key = (device, dtype)
    buf = _ZERO_SCALARS.get(key)
    if buf is None:
        buf = torch.zeros((1,), device=device, dtype=dtype)
        _ZERO_SCALARS[key] = buf
    return buf


def _is_fsdp_hook(hook: object) -> bool:
    """True for PyTorch/Halo FSDP2 infrastructure hooks, which only inspect autograd/unshard state, never values."""
    cur = hook
    for _ in range(4):
        mod = getattr(cur, "__module__", None) or ""
        if mod.startswith(_FSDP_HOOK_MODULE_PREFIXES):
            return True
        owner = getattr(cur, "__self__", None)
        if owner is not None:
            owner_mod = getattr(type(owner), "__module__", None) or ""
            if owner_mod.startswith(_FSDP_HOOK_MODULE_PREFIXES):
                return True
        wrapped = getattr(cur, "__wrapped__", None)
        if wrapped is None or wrapped is cur:
            break
        cur = wrapped
    return False


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def has_non_fsdp_hooks(module: nn.Module) -> bool:
    """True when ``module`` carries any user hook outside FSDP2's forward/backward lifecycle hooks."""
    for table in (
        module._forward_hooks,
        module._forward_pre_hooks,
        module._backward_hooks,
        module._backward_pre_hooks,
    ):
        for hook in table.values():
            if not _is_fsdp_hook(hook):
                return True
    return False


def can_skip_linear(linear: nn.Module, x: torch.Tensor) -> bool:
    """True when ``linear`` is a plain hook-free ``nn.Linear`` whose weight/bias match ``x`` without DTensor/autocast."""
    if type(linear) is not nn.Linear or _has_hooks(linear):
        return False
    weight = linear.weight
    if type(weight) not in (nn.Parameter, torch.Tensor) or isinstance(weight, DTensor):
        return False
    if weight.dtype != x.dtype or weight.device != x.device:
        return False
    bias = linear.bias
    if bias is not None:
        if type(bias) not in (nn.Parameter, torch.Tensor) or isinstance(bias, DTensor):
            return False
        if bias.dtype != x.dtype or bias.device != x.device:
            return False
    return x.ndim >= 2 and x.shape[-1] == weight.shape[1]


class LinearSkipForward(torch.autograd.Function):
    """Exact ``F.linear`` backward with zero-compute, 1-element-backed forward view when the output value is discarded."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        out_shape = (*x.shape[:-1], weight.shape[0])
        return _zero_scalar(x.device, x.dtype).expand(out_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        x2d = x.reshape(-1, x.shape[-1])
        dx = torch.mm(g2d, weight).view(x.shape) if ctx.needs_input_grad[0] else None
        dw = torch.mm(g2d.t(), x2d) if ctx.needs_input_grad[1] else None
        db = g2d.sum(dim=0) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return dx, dw, db


class AddSkipForward(torch.autograd.Function):
    """Exact residual add backward with zero-compute, 1-element-backed forward view when the sum is discarded."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor):
        return _zero_scalar(a.device, a.dtype).expand(a.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ga = grad_out if ctx.needs_input_grad[0] else None
        gb = grad_out if ctx.needs_input_grad[1] else None
        return ga, gb


def is_discarded_tail_linear(linear: nn.Module) -> bool:
    scope = active_recompute_scope()
    return (
        scope is not None and scope.is_recompute and scope.is_reentrant and id(linear) in scope.discarded_tail_linears
    )


def attach_tail_linear_skip(linear: nn.Module) -> bool:
    """Lazily wrap a plain hook-free ``nn.Linear`` instance to honor ``scope.discarded_tail_linears``. Returns True if usable."""
    if type(linear) is not nn.Linear or _has_hooks(linear):
        return False
    if getattr(linear.forward, _TAIL_SKIP_ATTR, False):
        return True
    orig_forward = linear.forward

    def forward(x: torch.Tensor) -> torch.Tensor:
        if is_discarded_tail_linear(linear) and can_skip_linear(linear, x):
            return LinearSkipForward.apply(x, linear.weight, linear.bias)
        return orig_forward(x)

    setattr(forward, _TAIL_SKIP_ATTR, True)
    linear.forward = forward
    return True


def add_or_skip_recompute(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Skip the dead elementwise add when the enclosing reentrant checkpoint recompute discards the sum."""
    scope = active_recompute_scope()
    if (
        scope is not None
        and scope.is_recompute
        and scope.is_reentrant
        and scope.discard_tail_add
        and a.shape == b.shape
        and a.dtype == b.dtype
        and a.device == b.device
    ):
        return AddSkipForward.apply(a, b)
    return a + b
