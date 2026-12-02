#!/usr/bin/env python
"""Checkpoint-recompute replay for EP MoE routing and expert sorting: pass 2 reuses pass 1's integer
plan and ``topk_indices`` while preserving exact gradients to live gate weights and router logits."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.moe_route_sort import replay_weight_sort, sort_routing_with_plan
from halo.models.gradient_checkpointing import RecomputeScope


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
