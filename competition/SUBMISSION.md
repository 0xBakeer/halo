# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `nemotron-3.5-lightning-sft-ep8`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@0xBakeer`
- Branch of the public fork that holds the final code: `work`

## What changed and why

In Halo 1.3.0, Nemotron-H's 23 Mamba-2 layers (58.0% of forward+backward step time on Nemotron 3.5 Lightning and 64.8% on Super VL) run through an eager FP32 PyTorch `torch.einsum` chunk scan (`halo/models/families/nemotron_h.py`) that materializes multi-gigabyte 5D intermediates and runs on SIMT FP32 rather than Tensor Cores, followed by an unfused per-group gated RMSNorm (`NemotronHRMSNormGated`). This submission adds original pure-Triton forward and backward kernels (`halo/kernels/mamba2_ssd.py` and `halo/kernels/rms_norm_gated.py`) keeping discretization, cumulative decay, `seq_idx` document isolation, and inter-chunk state passing in exact FP32 SRAM while running intra/inter-chunk contractions on Tensor Cores, pre-warmed at model load via `halo/models/kernel_warmups.py`.

## Result

Pending official `compare.py run nemotron-3.5-lightning-sft-ep8` measurements.

## How to reproduce

```bash
# Pending full compare.py run measurement
```

## What it builds on

Nothing (original pure-Triton kernels; exact algorithmic credit and references to be listed upon completion).

## Limits

Pending full verification across all 12 reference points and packed-document GPU tests.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@0xBakeer`, 2026-12-02
