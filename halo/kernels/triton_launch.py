"""Shared fast-launch cache for Triton ``CompiledKernel`` handles.

Bypasses Triton's Python ``JITFunction.run()`` specialization and signature-hashing path (~17 us -> ~8 us per
launch in Triton 3.6) while automatically invalidating cached handles whenever a kernel's ``device_caches`` is
cleared (as in ``no_compile_after_warmup`` unit tests).
"""

from __future__ import annotations

from typing import Any

import torch


def cuda_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def fast_call(
    kernel: Any,
    slots: list[Any] | None,
    idx: int,
    dev_idx: int,
    grid3: tuple[int, int, int],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    """Launch ``kernel`` via its cached ``CompiledKernel`` handle when ``slots`` is provided."""
    if slots is not None:
        ck = slots[idx]
        if ck is not None:
            dev_cache = kernel.device_caches.get(dev_idx)
            if dev_cache is not None and dev_cache[0]:
                ck[grid3](*args)
                return
            slots[idx] = None
        slots[idx] = kernel[grid3](*args, **kwargs)
        return
    kernel[grid3](*args, **kwargs)
