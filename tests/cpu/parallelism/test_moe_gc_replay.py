#!/usr/bin/env python
"""Checkpoint-recompute replay for EP MoE routing and expert sorting: pass 2 reuses pass 1's integer
plan and ``topk_indices`` while preserving exact gradients to live gate weights and router logits."""

from __future__ import annotations

from functools import partial

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.dead_recompute import AddSkipForward
from halo.kernels.moe_route_sort import replay_weight_sort, sort_routing_with_plan
from halo.models.gradient_checkpointing import RecomputeScope, active_recompute_scope, scoped_checkpoint_func


class _SortReplayLayer(EPExpertComputeMixin, nn.Module):
    def __init__(self, ep_size: int, experts_per_rank: int):
        super().__init__()
        self.ep_size = ep_size
        self.experts_per_rank = experts_per_rank
        self._use_grouped_mm = True


class _SigmoidRouter(EPGroupLimitedMoELayerBase):
    def __init__(self, num_experts: int, top_k: int, n_group: int, topk_group: int):
        nn.Module.__init__(self)
        self.num_experts = num_experts
        self.top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.norm_topk_prob = True
        self.routed_scaling_factor = 2.5
        self._forced_topk_indices = None

    @property
    def _native_balancing_attr(self) -> str | None:
        return None

    def _native_balancing_target(self):
        return None

    def _transient_balancing_bias(self, _scores):
        return None


class _SoftmaxRouter(_SigmoidRouter):
    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(router_logits, dim=-1)


def test_replay_weight_sort_matches_full_sort_forward_and_backward():
    gen = torch.Generator().manual_seed(17)
    experts = torch.randint(-1, 6, (19, 4), generator=gen)  # -1 and 4..5 are non-local
    local_mask = (experts >= 0) & (experts < 4)
    counts = tuple(torch.bincount(experts[local_mask], minlength=4).tolist())

    w_full = torch.randn(19, 4, generator=gen, dtype=torch.float64, requires_grad=True)
    w_replay = w_full.detach().clone().requires_grad_(True)
    token_idx, sw_full, expert_ids, offs, inv_map, dest = sort_routing_with_plan(experts, w_full, 4, counts)
    sw_replay = replay_weight_sort(w_replay, dest, token_idx.shape[0])

    assert torch.equal(sw_replay, sw_full)
    cot = torch.randn_like(sw_full)
    sw_full.backward(cot)
    sw_replay.backward(cot)
    assert torch.equal(w_replay.grad, w_full.grad)
    assert torch.count_nonzero(w_replay.grad[~local_mask]) == 0


def test_compute_gc_recompute_replays_sort_plan_with_live_weight_grads(monkeypatch):
    gen = torch.Generator().manual_seed(23)
    experts = torch.randint(-1, 5, (13, 3), generator=gen)
    local_mask = (experts >= 0) & (experts < 3)
    counts = tuple(torch.bincount(experts[local_mask], minlength=3).tolist())
    tokens = torch.randn(13, 8, generator=gen, dtype=torch.float64)
    weights_p1 = torch.rand(13, 3, generator=gen, dtype=torch.float64)
    weights_p2 = weights_p1.clone().requires_grad_(True)

    layer = _SortReplayLayer(ep_size=8, experts_per_rank=3)
    scope = RecomputeScope()
    sort_calls = 0
    real_sort = sort_routing_with_plan

    def counting_sort(*args, **kwargs):
        nonlocal sort_calls
        sort_calls += 1
        return real_sort(*args, **kwargs)

    monkeypatch.setattr("halo.distributed.expert_parallel.moe_layer.compute.sort_routing_with_plan", counting_sort)

    with scope:
        p1 = layer._sort_tokens_for_grouped_mm(tokens, experts, weights_p1, recv_counts=counts)
    with scope:
        p2 = layer._sort_tokens_for_grouped_mm(tokens, experts, weights_p2, recv_counts=counts)

    assert sort_calls == 1, "recompute pass must reuse pass 1's integer plan instead of re-sorting"
    for idx in (0, 1, 2, 3, 4, 5):
        assert torch.equal(p2[idx], p1[idx])
    cot = torch.randn_like(p2[3])
    p2[3].backward(cot)
    w_ref = weights_p1.clone().requires_grad_(True)
    ref = real_sort(experts, w_ref, 3, counts)[1]
    ref.backward(cot)
    assert torch.equal(weights_p2.grad, w_ref.grad)


@pytest.mark.parametrize("router_cls", [_SigmoidRouter, _SoftmaxRouter], ids=["sigmoid", "softmax"])
def test_group_limited_router_gc_replay_preserves_exact_logits_grad(router_cls):
    gen = torch.Generator().manual_seed(31)
    router = router_cls(num_experts=16, top_k=4, n_group=4, topk_group=2)
    logits = torch.randn(11, 16, generator=gen, dtype=torch.float64)

    logits_ref = logits.clone().requires_grad_(True)
    idx_ref, w_ref = router.route_tokens_to_experts(logits_ref)
    cot = torch.randn_like(w_ref)
    w_ref.backward(cot)

    scope = RecomputeScope()
    with scope, torch.no_grad():
        idx_p1, w_p1 = router.route_tokens_to_experts(logits)
    logits_p2 = logits.clone().requires_grad_(True)
    with scope:
        idx_p2, w_p2 = router.route_tokens_to_experts(logits_p2)
    w_p2.backward(cot)

    assert torch.equal(idx_p1, idx_ref) and torch.equal(idx_p2, idx_ref)
    torch.testing.assert_close(w_p1, w_ref, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(w_p2, w_ref, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(logits_p2.grad, logits_ref.grad, rtol=0.0, atol=1e-12)


class _FakePrefetchBackend:
    def __init__(self, events: list[str]):
        self.events = events
        self.combine_bwd_calls = 0

    def combine_forward(self, x: torch.Tensor, _topk_weights: torch.Tensor, _handle: object) -> torch.Tensor:
        return x * 2.0

    def combine_backward(self, grad_combined_x: torch.Tensor, _handle: object) -> torch.Tensor:
        self.combine_bwd_calls += 1
        self.events.append("combine_bwd")
        return grad_combined_x * 2.0


class _FakePrefetchDispatcher:
    def __init__(self, hidden_dim: int, events: list[str]):
        self._noop = False
        self.hidden_dim = hidden_dim
        self.backend = _FakePrefetchBackend(events)

    def combine(self, x: torch.Tensor, topk_weights: torch.Tensor, handle: object, *, owner: nn.Module):
        return ep_dispatcher.DeepEPDispatcher.combine(self, x, topk_weights, handle, owner=owner)


def test_combine_backward_prefetch_runs_before_pass2_and_handles_edge_cases():
    """Prefetch fires before Pass-2 recompute, preserves exact grads on contiguous and non-contiguous cotangents,
    falls back safely when grad_combined_x diverges, and drains on Pass-2 exceptions."""

    def _run_case(*, non_contiguous_grad: bool = False, mutate_inner_grad: bool = False, fail_pass2: bool = False):
        events: list[str] = []
        drained: list[bool] = []
        disp = _FakePrefetchDispatcher(hidden_dim=8, events=events)
        owner = nn.Linear(8, 8, bias=False)
        handle = object()
        ckpt = scoped_checkpoint_func(partial(checkpoint, use_reentrant=True))

        # Reset counters around each isolated test case.
        for k in ep_dispatcher._COMBINE_PREFETCH_COUNTERS:
            ep_dispatcher._COMBINE_PREFETCH_COUNTERS[k] = 0

        def block_fn(x: torch.Tensor) -> torch.Tensor:
            scope = active_recompute_scope()
            assert scope is not None
            scope.note_block_entry()
            if scope.is_recompute:
                events.append("pass2_body")
                if fail_pass2:
                    raise RuntimeError("boom in pass2")
            flat = x.view(-1, x.shape[-1])
            w = torch.ones((flat.shape[0], 2), dtype=torch.float32)
            routed = disp.combine(owner(flat), w, handle, owner=owner).view_as(x)
            if mutate_inner_grad and scope.is_recompute:
                routed = routed * 3.0
            if not scope.is_recompute:
                expected_shape, expected_dtype = tuple(x.shape), x.dtype

                def _launcher(g):
                    pref, real_drain, repl = ep_dispatcher.launch_combine_backward_prefetch(
                        disp, handle, g, expected_shape, expected_dtype
                    )

                    def _tracked_drain(p):
                        drained.append(True)
                        real_drain(p)

                    return pref, _tracked_drain, repl

                assert scope.arm_combine_backward_prefetch(_launcher)
            return AddSkipForward.apply(x, routed) if scope.is_recompute else x + routed

        torch.manual_seed(7)
        x = torch.randn(2, 4, 8, requires_grad=True)
        out = ckpt(block_fn, x)
        if non_contiguous_grad:
            # Transposed cotangent forces a non-contiguous grad_output into the pre-hook.
            cot = torch.randn(4, 2, 8).transpose(0, 1)
            assert not cot.is_contiguous()
        else:
            cot = torch.randn_like(out)
        if fail_pass2:
            with pytest.raises(RuntimeError, match="boom in pass2"):
                out.backward(cot)
            return (
                events,
                dict(ep_dispatcher._COMBINE_PREFETCH_COUNTERS),
                drained,
                disp.backend.combine_bwd_calls,
                None,
            )
        out.backward(cot)
        # Reference exact gradient without prefetch.
        x_ref = x.detach().clone().requires_grad_(True)
        scale = 6.0 if mutate_inner_grad else 2.0
        ref_out = x_ref + owner(x_ref.view(-1, 8)).view_as(x_ref) * scale
        ref_grad = torch.autograd.grad(ref_out, x_ref, cot)[0]
        torch.testing.assert_close(x.grad, ref_grad, rtol=1e-6, atol=1e-6)
        return events, dict(ep_dispatcher._COMBINE_PREFETCH_COUNTERS), drained, disp.backend.combine_bwd_calls, x.grad

    # 1. Contiguous normal path: combine_bwd executes BEFORE pass2_body, 1 launch / 1 consume / 0 fallback.
    ev, cnt, dr, calls, _ = _run_case()
    assert ev == ["combine_bwd", "pass2_body"], ev
    assert cnt == {"launched": 1, "consumed": 1, "fallback": 0}, cnt
    assert calls == 1 and dr == []

    # 2. Non-contiguous grad_output: pre-hook materializes contiguous replacement so ReplayCombine still hits.
    ev, cnt, dr, calls, _ = _run_case(non_contiguous_grad=True)
    assert ev == ["combine_bwd", "pass2_body"], ev
    assert cnt == {"launched": 1, "consumed": 1, "fallback": 0}, cnt
    assert calls == 1 and dr == []

    # 3. Mutated inner gradient: pointer/version check catches mismatch and falls back cleanly.
    ev, cnt, dr, calls, _ = _run_case(mutate_inner_grad=True)
    assert ev == ["combine_bwd", "pass2_body", "combine_bwd"], ev
    assert cnt == {"launched": 1, "consumed": 0, "fallback": 1}, cnt
    assert calls == 2

    # 4. Pass-2 exception before dispatcher.combine: RecomputeScope.__exit__ drains the prefetched stream.
    ev, cnt, dr, calls, _ = _run_case(fail_pass2=True)
    assert ev == ["combine_bwd", "pass2_body"], ev
    assert cnt == {"launched": 1, "consumed": 0, "fallback": 0}, cnt
    assert dr == [True] and calls == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
