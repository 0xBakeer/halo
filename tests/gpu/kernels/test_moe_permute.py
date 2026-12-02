#!/usr/bin/env python
"""Fused MoE permute/unpermute kernels match an fp64 ``index_add_`` reference, forward and backward.

Kernels walk sentinel-padded ``inv_map`` instead of materializing ``[recv_N, top_k, H]``, so cases cover sentinel
slots, token-less rows and empty dispatch.
"""

import torch

from halo.kernels import moe_permute
from halo.kernels.moe_permute import (
    MoEGatherPermute,
    MoEWeightedUnpermute,
    MoEWeightedUnpermuteSkipForward,
    build_inv_map,
    consume_verified_zero_padded,
    gather_reduce_rows,
    pad_rows_zero,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err

DTYPE_TOLS = ((torch.float32, 1e-5), (torch.bfloat16, 2e-2))
# A bf16 result accumulated in fp32 is the exact result rounded once; rounding a partial sum to bf16 lands 1.4x-1.7x
# that floor at dense routings.
BF16_FLOOR_RATIO_MAX = 1.1
# (tokens, top_k, hidden, fraction of the top_k slots that hold a row)
ROUTINGS = ((517, 8, 2816, 0.5), (64, 4, 100, 1.0), (33, 8, 1025, 0.1))


def _routing(n_tokens: int, top_k: int, n_sorted: int, generator: torch.Generator):
    slots = torch.arange(n_tokens, device="cuda").repeat_interleave(top_k)
    token_idx = slots[torch.randperm(slots.numel(), generator=generator, device="cuda")[:n_sorted]]
    return token_idx, build_inv_map(token_idx, n_tokens, top_k)


def _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, tol):
    out = MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)
    out.backward(grad)
    ref_out = expert_out.detach().double().requires_grad_(True)
    ref_w = weights.detach().double().requires_grad_(True)
    expected = torch.zeros(n_tokens, expert_out.shape[1], dtype=torch.float64, device="cuda")
    expected = expected.index_add(0, token_idx, ref_out * ref_w.unsqueeze(-1))
    expected.backward(grad.double())
    for got, want in ((out, expected.detach()), (expert_out.grad, ref_out.grad), (weights.grad, ref_w.grad)):
        assert max_abs_rel_err(got, want) < tol
        if got.dtype == torch.bfloat16:
            floor = fro_rel_err(want.to(torch.bfloat16), want)
            assert fro_rel_err(got, want) <= BF16_FLOOR_RATIO_MAX * floor, (fro_rel_err(got, want), floor)


def test_weighted_unpermute_matches_index_add(dtype, tol, n_tokens, top_k, hidden, fill):
    generator = torch.Generator(device="cuda").manual_seed(n_tokens)
    n_sorted = int(n_tokens * top_k * fill)
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    expert_out = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=dtype).requires_grad_(True)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=dtype).requires_grad_(True)
    grad = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=dtype)
    _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, tol)


def test_weighted_unpermute_takes_strided_inputs():
    """The backward kernel indexes saved tensors with unit strides, so it needs contiguous copies, and reads the
    incoming gradient at its own row stride."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    n_tokens, top_k, hidden = 257, 8, 704
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    wide_out = torch.randn(n_sorted, 2 * hidden, generator=generator, device="cuda").requires_grad_(True)
    wide_w = torch.rand(n_sorted, 2, generator=generator, device="cuda").requires_grad_(True)
    expert_out, weights = wide_out[:, :hidden], wide_w[:, 0]
    expert_out.retain_grad()
    weights.retain_grad()
    assert not expert_out.is_contiguous() and not weights.is_contiguous()
    grad = torch.randn(n_tokens, hidden + 64, generator=generator, device="cuda")[:, :hidden]
    assert grad.stride() == (hidden + 64, 1)
    _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, 1e-5)


def test_one_backward_compile_serves_every_gradient_row_stride():
    """Training hands the backward a row-strided view of the padded transport buffer; a new binary would compile inside
    the dispatch-combine span."""
    kernel = moe_permute._weighted_unpermute_bwd_kernel
    generator = torch.Generator(device="cuda").manual_seed(0)
    token_idx, inv_map = _routing(64, 2, 128, generator)

    def run(row_stride: int) -> None:
        expert_out = torch.randn(128, 360, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weights = torch.rand(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        grad = torch.randn(64, row_stride, device="cuda", dtype=torch.bfloat16)[:, :360]
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map).backward(grad)

    kernel.device_caches.clear()
    run(360)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for row_stride in (384, 361, 3072):
        run(row_stride)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row stride compiled a new binary"


def test_gather_reduce_sums_only_real_rows():
    src = torch.arange(1, 7, device="cuda", dtype=torch.float32).unsqueeze(-1).expand(6, 3).contiguous()
    inv_map = torch.tensor([[0, 3], [5, 6], [6, 6]], device="cuda")  # 6 == len(src): sentinel.
    out = gather_reduce_rows(src, inv_map)
    torch.testing.assert_close(out[:, 0], torch.tensor([1.0 + 4.0, 6.0, 0.0], device="cuda"))


def test_gather_reduce_takes_a_strided_weight():
    """The kernel indexes the weight with a unit stride, so a strided weight must reach it as a contiguous copy."""
    generator = torch.Generator(device="cuda").manual_seed(2)
    n_tokens, top_k, hidden = 65, 4, 300
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    src = torch.randn(n_sorted, hidden, generator=generator, device="cuda")
    weight = torch.rand(n_sorted, 3, generator=generator, device="cuda")[:, 1]
    assert not weight.is_contiguous()
    expected = torch.zeros(n_tokens, hidden, dtype=torch.float64, device="cuda")
    expected = expected.index_add(0, token_idx, src.double() * weight.double().unsqueeze(-1))
    assert max_abs_rel_err(gather_reduce_rows(src, inv_map, weight), expected) < 1e-5


def test_empty_dispatch():
    inv_map = torch.zeros(0, 8, dtype=torch.long, device="cuda")
    out = MoEWeightedUnpermute.apply(
        torch.zeros(0, 16, device="cuda"),
        torch.zeros(0, device="cuda"),
        torch.zeros(0, dtype=torch.long, device="cuda"),
        inv_map,
    )
    assert out.shape == (0, 16)


def test_weights_needing_no_grad_keep_no_expert_outputs(dtype):
    """The backward neither keeps nor reads expert outputs, writes the same gradient bit for bit, and runs the
    weight-gradient case's binary."""
    kernel = moe_permute._weighted_unpermute_bwd_kernel
    generator = torch.Generator(device="cuda").manual_seed(1)
    n_tokens, top_k, hidden = 129, 8, 1100
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    expert_out = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=dtype)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=dtype)
    grad = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=dtype)
    runs = {}
    for weights_need_grad in (True, False):
        eo, w = expert_out.clone().requires_grad_(True), weights.clone().requires_grad_(weights_need_grad)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = MoEWeightedUnpermute.apply(eo, w, token_idx, inv_map)
        out.backward(grad)
        runs[weights_need_grad] = (sum(t.numel() * t.element_size() for t in saved), eo.grad)
        if weights_need_grad:
            compiled = len(kernel.device_caches[torch.cuda.current_device()][0])
    (full_bytes, full_grad), (saved_bytes, expert_grad) = runs[True], runs[False]
    assert saved_bytes == full_bytes - expert_out.numel() * expert_out.element_size()
    assert torch.equal(expert_grad, full_grad)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == compiled, (
        "the frozen-weight backward compiled a binary of its own"
    )


def test_one_compile_serves_every_row_count():
    """The sorted-row count changes every step; its class (1, a multiple of 16, neither) must not select a new
    binary."""
    kernel = moe_permute._gather_reduce_kernel
    generator = torch.Generator(device="cuda").manual_seed(0)

    def run(n_tokens: int) -> None:
        token_idx, inv_map = _routing(n_tokens, 2, n_tokens * 2, generator)
        expert_out = torch.randn(n_tokens * 2, 256, device="cuda", dtype=torch.bfloat16)
        weights = torch.rand(n_tokens * 2, device="cuda", dtype=torch.bfloat16)
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)

    kernel.device_caches.clear()  # Start from an empty cache, whatever earlier checks compiled.
    run(8)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for n_tokens in (1, 3, 17, 24, 513):
        run(n_tokens)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row count compiled a new binary"


def test_zero_padded_gather_reduce_and_verification():
    """``pad_to`` writes zero-padded rows directly in ``_gather_reduce_kernel``; the verification tag accepts only an
    unmutated one-shot match and rejects in-place edits or second consumption."""
    generator = torch.Generator(device="cuda").manual_seed(99)
    n_tokens, top_k, hidden, padded = 131, 6, 2688, 2816
    n_sorted = n_tokens * top_k // 3
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    src = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=torch.bfloat16)

    # Poison allocator memory with non-zero bytes so missing tail zeros surface immediately.
    poison = torch.full((4 * 1024 * 1024,), 7.0, device="cuda", dtype=torch.bfloat16)
    del poison

    ref = gather_reduce_rows(src, inv_map, weights)
    view = gather_reduce_rows(src, inv_map, weights, pad_to=padded)
    assert view.shape == (n_tokens, hidden) and view.stride() == (padded, 1)
    assert torch.equal(view, ref)
    assert consume_verified_zero_padded(view, padded)
    full = torch.as_strided(view, (n_tokens, padded), (padded, 1))
    assert torch.equal(full[:, :hidden], ref)
    assert torch.count_nonzero(full[:, hidden:]) == 0
    # One-shot consumption prevents stale pointer reuse from passing a second time.
    assert not consume_verified_zero_padded(view, padded)

    # Mutating the view increments _version and forces the verification check to reject it.
    view2 = gather_reduce_rows(src, inv_map, weights, pad_to=padded)
    view2.mul_(1.0)
    assert not consume_verified_zero_padded(view2, padded)

    # Autograd round trip through MoEGatherPermute / MoEWeightedUnpermute with pad_to.
    # Wrap tokens in a passthrough Function (modeling _DeepEPDispatch) because PyTorch's leaf
    # AccumulateGrad clones non-contiguous grads back to the leaf's stride before storing .grad.
    captured: list[torch.Tensor] = []

    class _CaptureGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor) -> torch.Tensor:
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
            captured.append(grad_out)
            return grad_out

    tokens = torch.randn(
        n_tokens, hidden, generator=generator, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    eo = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = weights.clone().requires_grad_(True)
    perm = MoEGatherPermute.apply(_CaptureGrad.apply(tokens), token_idx, inv_map, padded)
    unperm = MoEWeightedUnpermute.apply(eo, w, token_idx, inv_map, padded)
    assert consume_verified_zero_padded(unperm, padded)
    (perm.sum() + unperm.sum()).backward()
    assert len(captured) == 1
    assert captured[0].stride() == (padded, 1)
    assert consume_verified_zero_padded(captured[0], padded)


def test_pad_rows_zero_triton_fallback():
    """One-pass Triton zero-pad handles contiguous, row-strided, 3D, and empty inputs."""
    generator = torch.Generator(device="cuda").manual_seed(11)
    for shape in ((37, 2688), (0, 2688), (3, 5, 2688)):
        t = torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
        padded = pad_rows_zero(t, 2816)
        assert padded.shape == (*shape[:-1], 2816)
        assert torch.equal(padded[..., :2688], t)
        assert torch.count_nonzero(padded[..., 2688:]) == 0
    wide = torch.randn(19, 3000, generator=generator, device="cuda", dtype=torch.bfloat16)[:, :2688]
    padded_strided = pad_rows_zero(wide, 2816)
    assert torch.equal(padded_strided[:, :2688], wide)
    assert torch.count_nonzero(padded_strided[:, 2688:]) == 0


def test_weighted_unpermute_skip_forward_matches_backward() -> None:
    """Recompute-only unpermute skips forward gather-reduce while matching backward gradients bit-for-bit."""
    for dtype in (torch.float32, torch.bfloat16):
        gen = torch.Generator(device="cuda").manual_seed(91)
        token_idx, inv_map = _routing(257, 6, 400, gen)
        y = torch.randn((400, 2688), generator=gen, device="cuda", dtype=dtype)
        w = torch.randn((400,), generator=gen, device="cuda", dtype=dtype)
        grad_out = torch.randn((257, 2688), generator=gen, device="cuda", dtype=dtype)

        y_ref, w_ref = y.clone().requires_grad_(True), w.clone().requires_grad_(True)
        MoEWeightedUnpermute.apply(y_ref, w_ref, token_idx, inv_map).backward(grad_out)

        y_skip, w_skip = y.clone().requires_grad_(True), w.clone().requires_grad_(True)
        dummy = MoEWeightedUnpermuteSkipForward.apply(y_skip, w_skip, token_idx, inv_map.shape[0])
        assert dummy.shape == (257, 2688) and dummy.untyped_storage().nbytes() == y.element_size()
        dummy.backward(grad_out)

        assert torch.equal(y_skip.grad, y_ref.grad)
        assert torch.equal(w_skip.grad, w_ref.grad)


@gpu_test_main(exact_world_size=1, prefix="moe_permute", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        for n_tokens, top_k, hidden, fill in ROUTINGS:
            record_check(
                checks,
                f"weighted_unpermute_matches_index_add[{dtype}-{n_tokens}x{top_k}x{hidden}]",
                lambda: test_weighted_unpermute_matches_index_add(dtype, tol, n_tokens, top_k, hidden, fill),
            )
    record_check(checks, "weighted_unpermute_takes_strided_inputs", test_weighted_unpermute_takes_strided_inputs)
    for dtype, _ in DTYPE_TOLS:
        record_check(
            checks,
            f"weights_needing_no_grad_keep_no_expert_outputs[{dtype}]",
            lambda: test_weights_needing_no_grad_keep_no_expert_outputs(dtype),
        )
    record_check(checks, "gather_reduce_sums_only_real_rows", test_gather_reduce_sums_only_real_rows)
    record_check(checks, "gather_reduce_takes_a_strided_weight", test_gather_reduce_takes_a_strided_weight)
    record_check(checks, "empty_dispatch", test_empty_dispatch)
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    record_check(
        checks,
        "one_backward_compile_serves_every_gradient_row_stride",
        test_one_backward_compile_serves_every_gradient_row_stride,
    )
    record_check(checks, "zero_padded_gather_reduce_and_verification", test_zero_padded_gather_reduce_and_verification)
    record_check(checks, "pad_rows_zero_triton_fallback", test_pad_rows_zero_triton_fallback)
    record_check(
        checks,
        "weighted_unpermute_skip_forward_matches_backward",
        test_weighted_unpermute_skip_forward_matches_backward,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
