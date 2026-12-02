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

In Halo 1.3.0, Nemotron-H's 23 Mamba-2 layers account for 58.0% of forward and backward step time on Nemotron 3.5 Lightning (64.8% on Super VL). They run through an eager FP32 PyTorch `torch.einsum` chunk scan (`halo/models/families/nemotron_h.py`) that materializes multi-gigabyte 5D intermediates on SIMT FP32 rather than Tensor Cores, followed by an unfused per-group gated RMSNorm (`NemotronHRMSNormGated`). This change adds Triton forward and backward kernels (`halo/kernels/mamba2_ssd.py` and `halo/kernels/rms_norm_gated.py`) that keep discretization, cumulative decay, `seq_idx` document isolation, and inter-chunk state passing in FP32 SRAM while running chunk contractions on Tensor Cores with load-time kernel warm-up via `halo/models/kernel_warmups.py`.

## Result

Pending official `compare.py run nemotron-3.5-lightning-sft-ep8` measurements.

## How to reproduce

```bash
# Pending compare.py run measurement
```

## What it builds on

Nothing (original Triton kernels; algorithmic references will be listed upon completion).

## Limits

Pending full verification across all 12 reference points and packed-document GPU tests.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@0xBakeer`, 2026-12-02
