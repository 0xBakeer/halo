"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_relu2 import fused_relu2, fused_relu2_enabled, is_relu2_activation
from halo.kernels.fused_router_linear import fused_bf16_linear_fp32_out, warm_fused_router_linear_kernels
from halo.models.moe.family_specs import NEMOTRON_H


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self._fused_relu2 = is_relu2_activation(self.act_fn)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Use the fused Triton relu2 kernel on CUDA (stays in input dtype); otherwise disable autocast so eager
        relu2's square does not promote to fp32 where ``grouped_mm`` casts nothing back."""
        if self._fused_relu2 and tokens.is_cuda and fused_relu2_enabled():
            return fused_relu2(tokens)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        w = getattr(getattr(self, "gate", None), "weight", None)
        if w is not None and w.is_cuda and w.dtype == torch.bfloat16 and w.ndim == 2:
            warm_fused_router_linear_kernels(w.device, w.shape[1], w.shape[0], top_k=self.top_k)
        return self._expert_activation(gate_up)

    def _uses_fused_bf16_router(self, flat: torch.Tensor) -> bool:
        gate = getattr(self, "gate", None)
        w = getattr(gate, "weight", None)
        return (
            gate is not None
            and not (
                gate._forward_hooks or gate._forward_pre_hooks or gate._backward_hooks or gate._backward_pre_hooks
            )
            and flat.is_cuda
            and w is not None
            and w.is_cuda
            and flat.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and flat.ndim == 2
            and w.ndim == 2
            and type(flat) is torch.Tensor
            and type(w) in (torch.Tensor, torch.nn.Parameter)
        )

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        return fused_bf16_linear_fp32_out(flat, self.gate.weight)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
