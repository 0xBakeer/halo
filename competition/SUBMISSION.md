# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `sft-step-time`
- Reference row: `nemotron-3.5-lightning-sft-ep8`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@0xBakeer`
- Branch of the public fork holding the final code: `work`

## What changed and why

In Halo 1.3.0, Nemotron 3.5 Lightning EP=8 SFT spends most of each step in eager FP32 Mamba-2 `torch.einsum` chunk scans and unfused gated RMSNorm. Extra step time comes from fragmented FSDP2 collectives plus MoE routing and recompute overhead. Synchronous DeepEP communication, chunk-fragmented Liger cross-entropy, and per-tensor optimizer launches add further latency. This submission removes those bottlenecks across four areas while preserving BF16 semantics with reentrant gradient checkpointing and an untouched benchmark kit:

1. Triton Mamba-2 SSD and fused mixer core (`halo/kernels/mamba2_ssd.py`, `halo/kernels/rms_norm_gated.py`; `halo/models/families/nemotron_h.py`): replaces eager FP32 einsum scans with Tensor Core Triton forward and backward kernels. These kernels use FP64 cumulative decay with fused `ddA`, group-shared `C @ B^T` reuse outside `save_for_backward`, and in-kernel `seq_idx` isolation. This area also adds a single-pass fused grouped gated RMSNorm backward plus a fused `_CausalConv1dMamba2SSDNorm` mixer core active on packed varlen batches.
2. MoE kernels and dead-tail recompute elision (`halo/kernels/fused_relu2.py`, `halo/kernels/fused_router_linear.py`, `halo/kernels/moe_permute.py`, `halo/kernels/moe_route_sort.py`, `halo/kernels/dead_recompute.py`; `halo/models/gradient_checkpointing.py`): adds Triton fused `relu2` alongside a BF16-to-FP32 router linear kernel. It replays MoE sort and router work across checkpoint Pass-2 while eliding zero-padding on padded hidden dimensions. Dead Pass-2 recompute tails are skipped on `Linear` plus `Add` and `MoEWeightedUnpermute` under a `has_non_fsdp_hooks` guard.
3. DeepEP communication overlap (`halo/distributed/expert_parallel/moe_layer/`; `halo/distributed/expert_parallel/deepep/dispatcher.py`): overlaps `combine` with shared-expert compute and prefetches `combine_backward` on a dedicated `comm_stream` ahead of checkpoint Pass-2 recompute at 2,048 or more tokens under `CUDA_DEVICE_MAX_CONNECTIONS=1`.
4. FSDP2 with Liger FLCE and Hopper optimizer (`halo/distributed/fsdp.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/optimizers/adamw_bf16.py`; `halo/trainers/parallelism/`): groups FSDP2 into parameter-bounded ZeRO-2 units with forward prefetch and stacked grad-norm `all_reduce`. Sync-free chunked Liger FLCE forward and backward run inside `NemotronH`, paired with fused Hopper multi-tensor `AdamWBF16`, deferred EP DP gradient sync, and `_foreach_*` balancing updates.

## Result

Measured with `compare.py run nemotron-3.5-lightning-sft-ep8 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2 --points all --repeats 3` on `8x NVIDIA H200` inside `hopper-1.3.0`; full provenance sits in `competition/artifacts/result.json`.

- Geometric mean across all 11 points (11 of 11 outside noise, all 7 correctness checks passed on every repeat): `6,448.8` to `12,416.0 tokens/s/GPU` (`1.9253x` speedup, `+92.53%`).
- Peak throughput and memory savings: `2.027x` at `1024x32` with `6.6 GiB` less peak VRAM, `2.023x` at `2048x20` with `8.0 GiB` less, `2.017x` at `4096x11` with `8.8 GiB` less, `2.004x` at `8192x6` with `9.6 GiB` less, `1.985x` at `16384x3` with `9.6 GiB` less, `1.902x` at `32768x1` with `6.5 GiB` less, and `1.687x` to `1.958x` across batch-1 points from `1024x1` through `16384x1`.

## How to reproduce

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on an `8x NVIDIA H200` node from the repo root, a single-point check takes about 6 minutes cold including model download and data build:

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 1024x32
```

Full 11-point, 3-repeat reference comparison:

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2 --points all --repeats 3
python scripts/benchmarks/reference/compare.py report <root>/results/nemotron-3.5-lightning-sft-ep8
```

## What it builds on

- Dao & Gu 2024, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*, `arXiv:2405.21060`, for the Mamba-2 SSD chunked dual formulation.
- Halo 1.3.0 baseline Nemotron-H patches with Elastic DeepEP dispatcher, FSDP2 wrapper, `AdamWBF16`, and Liger-Kernel integration. Original additions cover all Triton kernels, fused mixer core, dead-tail recompute elision, and async DeepEP overlap code.

## Limits

Benchmarked on `8x NVIDIA H200`, Hopper SM 9.0; Blackwell and H100 timings were not directly measured. The fused Conv1d-SSD-Norm mixer core requires `total_proj % 16 == 0` with `cache=None` and `attention_mask=None`; otherwise it uses the standalone Triton SSD path. Async DeepEP combine overlap and `combine_backward` prefetch activate at 2,048 or more tokens to avoid side-stream sync overhead at small batches. Small batch-1 points such as `1024x1` and `2048x1` remain partly bound by Python and autograd dispatch overhead.

## Acknowledgment

- Rules read and accepted by: `@0xBakeer`, 2026-12-02
