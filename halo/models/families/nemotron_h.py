"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from torch.autograd.function import once_differentiable

from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.distributed.expert_parallel.deepep.dispatcher import (
    combine_prefetch_enabled,
    combine_prefetch_min_tokens,
    launch_combine_backward_prefetch,
)
from halo.env import env_flag, env_str
from halo.kernels.dead_recompute import (
    add_or_skip_recompute,
    attach_tail_linear_skip,
    dead_recompute_skip_enabled,
    has_non_fsdp_hooks,
)
from halo.kernels.fused_relu2 import fused_relu2, fused_relu2_enabled, is_relu2_activation, warm_fused_relu2_kernels
from halo.kernels.mamba2_ssd import (
    _ssd_backward_core,
    _ssd_forward_core,
    mamba2_ssd_chunk_scan,
    mamba2_ssd_chunk_scan_packed_xbc,
    resolve_mamba2_dot_mode,
    warm_mamba2_ssd_kernels,
)
from halo.kernels.rms_norm_gated import (
    _grouped_rms_norm_gated_bwd_core,
    _grouped_rms_norm_gated_fwd_core,
    grouped_rms_norm_gated,
    warm_grouped_rms_norm_gated_kernels,
)

try:
    import causal_conv1d_cuda as _causal_conv1d_cuda
except ImportError:
    _causal_conv1d_cuda = None
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
_NORM_FORWARD_ATTR = "_halo_mamba2_rms_norm_gated"
_MLP_FORWARD_ATTR = "_halo_fused_relu2_mlp"
_BLOCK_FORWARD_ATTR = "_halo_dead_recompute_block"
_SUPPORTED_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_AUTO_SSD_DTYPES = (torch.bfloat16, torch.float16)


def uses_mamba2_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MAMBA2_KERNELS", True)


def resolve_mamba2_precision() -> str:
    """Contraction precision for the Triton Mamba-2 SSD kernels (``auto``, ``bf16``, ``tf32`` or ``ieee``)."""
    return env_str("HALO_MAMBA2_PRECISION", "auto") or "auto"


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)
_seq_idx_i32 = TensorMemo(
    lambda t: t if (t.dtype == torch.int32 and t.is_contiguous()) else t.to(torch.int32).contiguous()
)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        precision = resolve_mamba2_precision()
        ssd_dtypes = _AUTO_SSD_DTYPES if precision.strip().lower() == "auto" else _SUPPORTED_KERNEL_DTYPES
        if (
            uses_mamba2_kernels()
            and hidden_states.is_cuda
            and hidden_states.numel() > 0
            and hidden_states.dtype in ssd_dtypes
        ):
            if seq_idx is not None and (initial_states is not None or return_final_states):
                layout = _row_layout(seq_idx)
                if sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
                    raise ValueError(
                        "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                        "training rows, which take none."
                    )
            return mamba2_ssd_chunk_scan(
                hidden_states,
                dt,
                A,
                B,
                C,
                chunk_size,
                D=D,
                dt_bias=dt_bias,
                initial_states=initial_states,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
                return_final_states=return_final_states,
                seq_idx=seq_idx,
                precision=precision,
            )
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


_CONV1D_BWD_STRIDED_DX_OK: bool | None = None


def _causal_conv1d_fwd_direct(
    x_t: torch.Tensor,
    weight_2d: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    silu_activation: bool,
) -> torch.Tensor:
    """Run ``causal_conv1d_cuda.causal_conv1d_fwd`` directly into a compact channels-last ``[B, L, C]`` buffer."""
    assert _causal_conv1d_cuda is not None
    batch, dim, seqlen = x_t.shape
    out_blc = torch.empty((batch, seqlen, dim), device=x_t.device, dtype=x_t.dtype)
    _causal_conv1d_cuda.causal_conv1d_fwd(
        x_t, weight_2d, bias, seq_idx, None, out_blc.transpose(1, 2), None, silu_activation
    )
    return out_blc


def _causal_conv1d_bwd_direct(
    x_t: torch.Tensor,
    weight_2d: torch.Tensor,
    bias: torch.Tensor | None,
    dout_t: torch.Tensor,
    seq_idx: torch.Tensor | None,
    dx_t: torch.Tensor,
    silu_activation: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run ``causal_conv1d_cuda.causal_conv1d_bwd`` in place into strided ``dx_t`` when supported."""
    global _CONV1D_BWD_STRIDED_DX_OK
    assert _causal_conv1d_cuda is not None
    dweight = torch.zeros_like(weight_2d, dtype=torch.float32)
    dbias = torch.zeros_like(bias, dtype=torch.float32) if bias is not None else None
    if _CONV1D_BWD_STRIDED_DX_OK is not False:
        try:
            _causal_conv1d_cuda.causal_conv1d_bwd(
                x_t, weight_2d, bias, dout_t, seq_idx, None, None, dx_t, dweight, dbias, None, silu_activation
            )
            _CONV1D_BWD_STRIDED_DX_OK = True
            return dx_t, dweight, dbias
        except RuntimeError:
            _CONV1D_BWD_STRIDED_DX_OK = False
            dweight.zero_()
            if dbias is not None:
                dbias.zero_()
    batch, dim, seqlen = x_t.shape
    dx_compact = torch.empty((batch, seqlen, dim), device=x_t.device, dtype=x_t.dtype).transpose(1, 2)
    _causal_conv1d_cuda.causal_conv1d_bwd(
        x_t, weight_2d, bias, dout_t, seq_idx, None, None, dx_compact, dweight, dbias, None, silu_activation
    )
    return dx_compact, dweight, dbias


class _CausalConv1dMamba2SSDNorm(torch.autograd.Function):
    """Fused autograd boundary for ``split(projected_states) -> causal_conv1d -> Mamba-2 SSD -> grouped gated RMSNorm``.

    Allocates a single ``d_proj`` buffer in backward and writes ``dgate``, ``dx_conv``, and ``ddt`` directly into its
    slices, eliminating ``SplitBackward0``'s ``torch.cat`` (~31 GB/step at 32k, ~47 GB/step at 49k), ``gate.clone()``
    (~12 GB/step), and three intermediate autograd nodes. Name retains ``CausalConv1d`` because it runs the CUDA conv
    kernel directly.
    """

    @staticmethod
    def forward(
        ctx,
        projected_states: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        A_log: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        norm_weight: torch.Tensor,
        seq_idx: torch.Tensor | None,
        nheads: int,
        headdim: int,
        ngroups: int,
        dstate: int,
        chunk_size: int,
        group_size: int,
        eps: float,
        dt_min: float,
        dt_max: float,
        dot_mode: int,
        silu_activation: bool,
    ) -> torch.Tensor:
        batch, seqlen, _ = projected_states.shape
        d_inner = nheads * headdim
        gn = ngroups * dstate
        conv_dim = d_inner + 2 * gn
        proj_c = projected_states if projected_states.is_contiguous() else projected_states.contiguous()
        gate = proj_c[..., :d_inner]
        xbc_in = proj_c[..., d_inner : d_inner + conv_dim]
        dt = proj_c[..., d_inner + conv_dim :]

        conv_w_2d = conv_weight.squeeze(1)
        if not (conv_w_2d.stride(0) == 1 or conv_w_2d.is_contiguous()):
            conv_w_2d = conv_w_2d.contiguous()
        conv_b_c = conv_bias.contiguous() if conv_bias is not None else None
        conv_out_c = _causal_conv1d_fwd_direct(xbc_in.transpose(1, 2), conv_w_2d, conv_b_c, seq_idx, silu_activation)

        x = conv_out_c[..., :d_inner].view(batch, seqlen, nheads, headdim)
        B = conv_out_c[..., d_inner : d_inner + gn].view(batch, seqlen, ngroups, dstate)
        C = conv_out_c[..., d_inner + gn :].view(batch, seqlen, ngroups, dstate)
        A_c = -torch.exp(A_log.float())
        needs_any_grad = any(ctx.needs_input_grad[:7])
        scan_out, _final, ssd_saved, saved_cb, _init = _ssd_forward_core(
            x,
            dt,
            A_c,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            None,
            True,
            dt_min,
            dt_max,
            seq_idx,
            dot_mode,
            needs_any_grad,
        )
        normed_2d, rstd, scan_2d, _gate_2d, nw_c = _grouped_rms_norm_gated_fwd_core(
            scan_out.reshape(batch, seqlen, d_inner),
            gate,
            norm_weight,
            group_size,
            eps,
            compact_gate_for_bwd=False,
        )
        if needs_any_grad:
            _x, _dt_in, A_s, _B_in, _C_in, D_c, bias_c, seq_c, dt_out, dA_cumsum, states_in = ssd_saved
            ctx.save_for_backward(
                proj_c,
                conv_w_2d,
                conv_b_c,
                conv_out_c,
                A_s,
                D_c,
                bias_c,
                seq_c,
                dt_out,
                dA_cumsum,
                states_in,
                scan_2d,
                nw_c,
                rstd,
            )
            ctx._cached_cb_group = saved_cb
            ctx.meta = (
                batch,
                seqlen,
                nheads,
                headdim,
                ngroups,
                dstate,
                chunk_size,
                group_size,
                dt_min,
                dt_max,
                dot_mode,
                silu_activation,
                A_log.dtype,
                conv_weight.shape,
                conv_weight.dtype,
                conv_bias.dtype if conv_bias is not None else None,
            )
        return normed_2d.view(batch, seqlen, d_inner)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        (
            proj_c,
            conv_w_2d,
            conv_b_c,
            conv_out_c,
            A_c,
            D_c,
            bias_c,
            seq_c,
            dt_out,
            dA_cumsum,
            states_in,
            scan_2d,
            nw_c,
            rstd,
        ) = ctx.saved_tensors
        saved_cb = getattr(ctx, "_cached_cb_group", None)
        ctx._cached_cb_group = None
        (
            batch,
            seqlen,
            nheads,
            headdim,
            ngroups,
            dstate,
            chunk_size,
            group_size,
            dt_min,
            dt_max,
            dot_mode,
            silu_activation,
            a_log_dtype,
            conv_w_shape,
            conv_w_dtype,
            conv_b_dtype,
        ) = ctx.meta
        d_inner = nheads * headdim
        gn = ngroups * dstate
        conv_dim = d_inner + 2 * gn
        rows = batch * seqlen

        d_proj = torch.empty_like(proj_c)
        dgate_view = d_proj[..., :d_inner].view(rows, d_inner)
        dscan_2d, _, dnorm_w = _grouped_rms_norm_gated_bwd_core(
            grad_output,
            scan_2d,
            proj_c[..., :d_inner].view(rows, d_inner),
            nw_c,
            rstd,
            group_size,
            need_dw=ctx.needs_input_grad[6],
            dgate_out=dgate_view,
        )

        d_xbc = torch.empty_like(conv_out_c)
        dx_view = d_xbc[..., :d_inner].view(batch, seqlen, nheads, headdim)
        dB_view = d_xbc[..., d_inner : d_inner + gn].view(batch, seqlen, ngroups, dstate)
        dC_view = d_xbc[..., d_inner + gn :].view(batch, seqlen, ngroups, dstate)
        ddt_view = d_proj[..., d_inner + conv_dim :]

        _, _, dA_log, _, _, dD, ddt_bias, _ = _ssd_backward_core(
            conv_out_c[..., :d_inner].view(batch, seqlen, nheads, headdim),
            proj_c[..., d_inner + conv_dim :],
            A_c,
            conv_out_c[..., d_inner : d_inner + gn].view(batch, seqlen, ngroups, dstate),
            conv_out_c[..., d_inner + gn :].view(batch, seqlen, ngroups, dstate),
            D_c,
            bias_c,
            seq_c,
            dt_out,
            dA_cumsum,
            states_in,
            saved_cb,
            dscan_2d.view(batch, seqlen, nheads, headdim),
            None,
            chunk_size,
            True,
            dt_min,
            dt_max,
            dot_mode,
            need_dA=ctx.needs_input_grad[3],
            compute_dD=D_c is not None and ctx.needs_input_grad[4],
            need_ddt_bias=bias_c is not None and ctx.needs_input_grad[5],
            need_dinit=False,
            init_dtype=torch.float32,
            dx_out=dx_view,
            dB_out=dB_view,
            dC_out=dC_view,
            ddt_out=ddt_view,
            scale_dA_by_A=True,
        )
        if dA_log is not None and dA_log.dtype != a_log_dtype:
            dA_log = dA_log.to(a_log_dtype)

        xbc_in_t = proj_c[..., d_inner : d_inner + conv_dim].transpose(1, 2)
        dx_conv_t = d_proj[..., d_inner : d_inner + conv_dim].transpose(1, 2)
        dx_ret, dconv_w_2d, dconv_b = _causal_conv1d_bwd_direct(
            xbc_in_t, conv_w_2d, conv_b_c, d_xbc.transpose(1, 2), seq_c, dx_conv_t, silu_activation
        )
        if dx_ret.data_ptr() != dx_conv_t.data_ptr():
            dx_conv_t.copy_(dx_ret)
        dconv_w = dconv_w_2d.to(conv_w_dtype).view(conv_w_shape) if ctx.needs_input_grad[1] else None
        dconv_b_out = (
            dconv_b.to(conv_b_dtype)
            if (dconv_b is not None and conv_b_dtype is not None and ctx.needs_input_grad[2])
            else None
        )
        return (
            d_proj if ctx.needs_input_grad[0] else None,
            dconv_w,
            dconv_b_out,
            dA_log,
            dD,
            ddt_bias,
            dnorm_w,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if (
            len(args) == 1
            and uses_mamba2_kernels()
            and nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan
            and nemotron_modeling.mamba2_split_conv1d_scan_combined is _no_fused_scan
            and kwargs.get("cache") is None
            and kwargs.get("cache_params") is None
            and kwargs.get("attention_mask") is None
            and kwargs.get("initial_states") is None
            and not kwargs.get("return_final_states", False)
            and kwargs.get("final_states_out") is None
            and not has_non_fsdp_hooks(self)
            and nemotron_modeling.causal_conv1d_fn is not None
        ):
            hidden_states = args[0]
            precision = resolve_mamba2_precision()
            ssd_dtypes = _AUTO_SSD_DTYPES if precision.strip().lower() == "auto" else _SUPPORTED_KERNEL_DTYPES
            if hidden_states.is_cuda and hidden_states.numel() > 0 and hidden_states.dtype in ssd_dtypes:
                batch_size, seq_len, _ = hidden_states.shape
                projected_states = self.in_proj(hidden_states)
                seq_idx = kwargs.get("seq_idx")
                seq_idx_i32 = _seq_idx_i32(seq_idx) if seq_idx is not None else None
                norm_mod = self.norm
                if (
                    _causal_conv1d_cuda is not None
                    and (projected_states.shape[-1] & 15) == 0
                    and self.activation in ("silu", "swish", None)
                    and type(norm_mod) is nemotron_modeling.NemotronHRMSNormGated
                    and getattr(type(norm_mod).forward, _NORM_FORWARD_ATTR, False)
                    and not has_non_fsdp_hooks(norm_mod)
                ):
                    dt_min, dt_max = float(self.time_step_limit[0]), float(self.time_step_limit[1])
                    dot_mode = resolve_mamba2_dot_mode(precision, projected_states.dtype)
                    with torch.autocast(hidden_states.device.type, enabled=False):
                        scan_output = _CausalConv1dMamba2SSDNorm.apply(
                            projected_states,
                            self.conv1d.weight,
                            self.conv1d.bias,
                            self.A_log,
                            self.D,
                            self.dt_bias,
                            norm_mod.weight,
                            seq_idx_i32,
                            self.num_heads,
                            self.head_dim,
                            self.n_groups,
                            self.ssm_state_size,
                            self.chunk_size,
                            norm_mod.group_size,
                            float(norm_mod.variance_epsilon),
                            dt_min,
                            dt_max,
                            dot_mode,
                            self.activation in ("silu", "swish"),
                        )
                    return self.out_proj(scan_output)

                gate, hidden_states_B_C, dt = projected_states.split(
                    [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
                )
                conv_kwargs = {"seq_idx": seq_idx_i32} if seq_idx_i32 is not None else {}
                conv_out = nemotron_modeling.causal_conv1d_fn(
                    hidden_states_B_C.transpose(1, 2),
                    self.conv1d.weight.squeeze(1),
                    self.conv1d.bias,
                    activation=self.activation,
                    **conv_kwargs,
                ).transpose(1, 2)
                with torch.autocast(hidden_states.device.type, enabled=False):
                    A = -torch.exp(self.A_log.float())
                    scan_output = mamba2_ssd_chunk_scan_packed_xbc(
                        conv_out,
                        dt,
                        A,
                        self.num_heads,
                        self.head_dim,
                        self.n_groups,
                        self.ssm_state_size,
                        self.chunk_size,
                        D=self.D,
                        dt_bias=self.dt_bias,
                        dt_softplus=True,
                        dt_limit=self.time_step_limit,
                        seq_idx=seq_idx_i32,
                        precision=precision,
                    )
                scan_output = self.norm(scan_output.reshape(batch_size, seq_len, -1), gate)
                return self.out_proj(scan_output)
        return original_forward(self, *args, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def _patch_rms_norm_gated() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    if getattr(norm_cls.forward, _NORM_FORWARD_ATTR, False):
        return
    original = norm_cls.forward

    @functools.wraps(original)
    def forward(self, hidden_states, gate=None):
        if (
            uses_mamba2_kernels()
            and hidden_states.is_cuda
            and hidden_states.numel() > 0
            and hidden_states.dtype in _SUPPORTED_KERNEL_DTYPES
            and (gate is None or (gate.is_cuda and gate.dtype in _SUPPORTED_KERNEL_DTYPES))
            and type(self.weight) is nn.Parameter
            and self.weight.is_cuda
            and self.weight.dtype in _SUPPORTED_KERNEL_DTYPES
            and not has_non_fsdp_hooks(self)
        ):
            return grouped_rms_norm_gated(hidden_states, gate, self.weight, self.group_size, self.variance_epsilon)
        return original(self, hidden_states, gate)

    setattr(forward, _NORM_FORWARD_ATTR, True)
    patch_layer_forward(norm_cls, forward)


def _mlp_uses_relu2(module: nn.Module) -> bool:
    act_fn = getattr(module, "act_fn", None)
    cached = getattr(module, "_halo_relu2_cache", None)
    if cached is not None and cached[0] is act_fn:
        return cached[1]
    matched = is_relu2_activation(act_fn)
    module._halo_relu2_cache = (act_fn, matched)
    return matched


def _patch_nemotron_h_mlp() -> None:
    mlp_cls = nemotron_modeling.NemotronHMLP
    if getattr(mlp_cls.forward, _MLP_FORWARD_ATTR, False):
        return
    original = mlp_cls.forward

    @functools.wraps(original)
    def forward(self, x):
        if (
            fused_relu2_enabled()
            and x.is_cuda
            and x.numel() > 0
            and x.dtype in _SUPPORTED_KERNEL_DTYPES
            and not has_non_fsdp_hooks(self)
            and _mlp_uses_relu2(self)
        ):
            return self.down_proj(fused_relu2(self.up_proj(x)))
        return original(self, x)

    setattr(forward, _MLP_FORWARD_ATTR, True)
    patch_layer_forward(mlp_cls, forward)


def _block_tail_linears(mixer: nn.Module) -> tuple[nn.Module, ...]:
    """Direct tail linear projections whose forward output feeds only linear adds before ``NemotronHBlock`` returns."""
    candidates = []
    for attr in ("out_proj", "o_proj", "down_proj", "fc2_latent_proj"):
        mod = getattr(mixer, attr, None)
        if type(mod) is nn.Linear:
            candidates.append(mod)
    shared = getattr(mixer, "shared_experts", None)
    if shared is not None and not has_non_fsdp_hooks(shared):
        down = getattr(shared, "down_proj", None)
        if type(down) is nn.Linear:
            candidates.append(down)
    return tuple(candidates)


def _maybe_arm_combine_prefetch(scope, mixer: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor) -> None:
    """Arm async Pass-2 ``combine_backward`` prefetch for an identity-tailed Elastic DeepEP MoE block."""
    if not (
        combine_prefetch_enabled()
        and scope.is_reentrant
        and not scope.is_recompute
        and residual.is_cuda
        and residual.shape == hidden_states.shape
        and residual.dtype == hidden_states.dtype
        and residual.ndim >= 2
        and residual.shape[-1] > 0
    ):
        return
    num_tokens = residual.numel() // residual.shape[-1]
    if num_tokens < combine_prefetch_min_tokens():
        return
    if getattr(mixer, "ep_size", 1) <= 1 or getattr(mixer, "expert_tp_size", 1) != 1:
        return
    fc2 = getattr(mixer, "fc2_latent_proj", None)
    if fc2 is not None and type(fc2) is not nn.Identity:
        return
    ep_cfg = getattr(mixer, "ep_config", None)
    if ep_cfg is None or (ep_cfg.uses_backward_grad_hooks and not getattr(ep_cfg, "defer_dp_grad_hooks", False)):
        return
    dispatcher = getattr(mixer, "dispatcher", None)
    if dispatcher is None or not isinstance(getattr(dispatcher, "backend", None), _ElasticBackend):
        return
    last = scope._last_combine
    if last is None or last[0] is not dispatcher:
        return
    handle = last[1]
    expected_shape = tuple(residual.shape)
    expected_dtype = residual.dtype
    scope.arm_combine_backward_prefetch(
        lambda grad_out: launch_combine_backward_prefetch(dispatcher, handle, grad_out, expected_shape, expected_dtype)
    )


def _patch_nemotron_h_block() -> None:
    block_cls = nemotron_modeling.NemotronHBlock
    if getattr(block_cls.forward, _BLOCK_FORWARD_ATTR, False):
        return
    original = block_cls.forward

    @functools.wraps(original)
    def forward(
        self,
        hidden_states,
        cache=None,
        attention_mask=None,
        position_ids=None,
        use_cache=False,
        **kwargs,
    ):
        scope = active_recompute_scope()
        if scope is not None:
            scope.note_block_entry()
        if (
            cache is not None
            or kwargs.get("past_key_values") is not None
            or use_cache
            or has_non_fsdp_hooks(self)
            or has_non_fsdp_hooks(self.mixer)
        ):
            return original(
                self,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )

        residual = hidden_states
        norm_dtype = self.norm.weight.dtype
        norm_in = hidden_states if hidden_states.dtype == norm_dtype else hidden_states.to(dtype=norm_dtype)
        hidden_states = self.norm(norm_in)

        do_skip = scope is not None and scope.is_recompute and scope.is_reentrant and dead_recompute_skip_enabled()
        if not do_skip:
            if self.block_type == "linear_attention":
                hidden_states = self.mixer(
                    hidden_states,
                    cache=cache,
                    attention_mask=attention_mask,
                    **kwargs,
                )
            elif self.block_type == "full_attention":
                hidden_states, _ = self.mixer(
                    hidden_states=hidden_states,
                    cache=cache,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=use_cache,
                    **kwargs,
                )
            else:
                hidden_states = self.mixer(hidden_states)
                if scope is not None:
                    _maybe_arm_combine_prefetch(scope, self.mixer, residual, hidden_states)
            return residual + hidden_states

        cached = getattr(self, "_halo_tail_linears_cache", None)
        if cached is not None and cached[0] is self.mixer:
            shared_mod, tail_linears = cached[1], cached[2]
        else:
            shared_mod = getattr(self.mixer, "shared_experts", None)
            tail_linears = tuple(lin for lin in _block_tail_linears(self.mixer) if attach_tail_linear_skip(lin))
            self._halo_tail_linears_cache = (self.mixer, shared_mod, tail_linears)
        if shared_mod is not None and has_non_fsdp_hooks(shared_mod):
            tail_linears = tuple(lin for lin in tail_linears if lin is not getattr(shared_mod, "down_proj", None))
        marked: list[int] = []
        for lin in tail_linears:
            lid = id(lin)
            if lid not in scope.discarded_tail_linears:
                scope.discarded_tail_linears.add(lid)
                marked.append(lid)
        prev_add = scope.discard_tail_add
        scope.discard_tail_add = True
        try:
            if self.block_type == "linear_attention":
                hidden_states = self.mixer(
                    hidden_states,
                    cache=cache,
                    attention_mask=attention_mask,
                    **kwargs,
                )
            elif self.block_type == "full_attention":
                hidden_states, _ = self.mixer(
                    hidden_states=hidden_states,
                    cache=cache,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=use_cache,
                    **kwargs,
                )
            else:
                hidden_states = self.mixer(hidden_states)
            return add_or_skip_recompute(residual, hidden_states)
        finally:
            scope.discard_tail_add = prev_add
            for lid in marked:
                scope.discarded_tail_linears.discard(lid)

    setattr(forward, _BLOCK_FORWARD_ATTR, True)
    patch_layer_forward(block_cls, forward)


def warm_nemotron_h_mamba_kernels(model: nn.Module) -> None:
    """Compile Triton Mamba-2 SSD, grouped gated RMSNorm, and fused relu2 kernels for every CUDA layout of ``model``.
    Rank-local, no collective."""
    if not torch.cuda.is_available():
        return
    if fused_relu2_enabled():
        relu2_layouts: set[tuple] = set()
        for module in model.modules():
            if isinstance(module, nemotron_modeling.NemotronHMLP) and _mlp_uses_relu2(module):
                up_w = getattr(getattr(module, "up_proj", None), "weight", None)
                if up_w is not None and up_w.device.type == "cuda" and up_w.dtype in _SUPPORTED_KERNEL_DTYPES:
                    warm_dtypes = {up_w.dtype, torch.bfloat16} if up_w.dtype == torch.float32 else {up_w.dtype}
                    for warm_dtype in warm_dtypes:
                        relu2_layouts.add((up_w.device, warm_dtype, up_w.shape[0]))
        for device, dtype, width in sorted(relu2_layouts, key=str):
            warm_fused_relu2_kernels(device, dtype, width)
    if not uses_mamba2_kernels():
        return
    precision = resolve_mamba2_precision()
    mixer_layouts: set[tuple] = set()
    norm_layouts: set[tuple] = set()
    for module in model.modules():
        if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer):
            weight = module.in_proj.weight
            norm = module.norm
            nw = norm.weight if isinstance(norm, nemotron_modeling.NemotronHRMSNormGated) else None
            act_dtype = (
                weight.dtype if weight.dtype in _SUPPORTED_KERNEL_DTYPES else (nw.dtype if nw is not None else None)
            )
            if weight.device.type == "cuda" and act_dtype in _SUPPORTED_KERNEL_DTYPES:
                d_dtype = module.D.dtype if module.D.dtype in _SUPPORTED_KERNEL_DTYPES else act_dtype
                bias_dtype = module.dt_bias.dtype if module.dt_bias.dtype in _SUPPORTED_KERNEL_DTYPES else act_dtype
                warm_dtypes = (
                    {torch.bfloat16}
                    if act_dtype == torch.float32 and precision.strip().lower() == "auto"
                    else ({act_dtype, torch.bfloat16} if act_dtype == torch.float32 else {act_dtype})
                )
                for warm_dtype in warm_dtypes:
                    mixer_layouts.add(
                        (
                            weight.device,
                            warm_dtype,
                            module.num_heads,
                            module.head_dim,
                            module.n_groups,
                            module.ssm_state_size,
                            module.chunk_size,
                            d_dtype,
                            bias_dtype,
                            bool(module.D.requires_grad),
                        )
                    )
            if (
                nw is not None
                and nw.device.type == "cuda"
                and nw.dtype in _SUPPORTED_KERNEL_DTYPES
                and act_dtype in _SUPPORTED_KERNEL_DTYPES
            ):
                for x_dtype in {torch.float32, act_dtype}:
                    norm_layouts.add(
                        (
                            nw.device,
                            x_dtype,
                            act_dtype,
                            nw.dtype,
                            nw.numel(),
                            norm.group_size,
                            norm.variance_epsilon,
                            bool(nw.requires_grad),
                        )
                    )
    for device, dtype, nheads, headdim, ngroups, dstate, chunk_size, d_dtype, bias_dtype, d_req_grad in sorted(
        mixer_layouts, key=str
    ):
        warm_mamba2_ssd_kernels(
            device,
            dtype,
            nheads,
            headdim,
            ngroups,
            dstate,
            chunk_size,
            d_dtype=d_dtype,
            dt_bias_dtype=bias_dtype,
            d_requires_grad=d_req_grad,
            precision=precision,
        )
    for device, x_dtype, gate_dtype, weight_dtype, hidden, group_size, eps, w_req_grad in sorted(
        norm_layouts, key=str
    ):
        warm_grouped_rms_norm_gated_kernels(
            device, x_dtype, gate_dtype, weight_dtype, hidden, group_size, eps, weight_requires_grad=w_req_grad
        )


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHMLP.forward, ("self", "x"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHBlock.forward,
        ("self", "hidden_states", "cache", "attention_mask", "position_ids", "use_cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_rms_norm_gated()
    _patch_nemotron_h_mlp()
    _patch_nemotron_h_block()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(warm_nemotron_h_mamba_kernels)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan (Triton SSD + grouped gated RMSNorm), its time-step limit, Radio's "
            "lambda1, and PEFT's Mamba target check to admit out_proj"
        )
