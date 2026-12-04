# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `nemotron-3.5-lightning-sft-ep8`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@0xBakeer`
- Branch of the public fork that holds the final code: `work`

## What changed and why

In Halo 1.3.0, Nemotron 3.5 Lightning EP=8 SFT spends most of each step in eager FP32 Mamba-2 `torch.einsum` chunk scans, unfused gated RMSNorm, fragmented per-block FSDP2 collectives, MoE router/permute/recompute overhead, synchronous DeepEP communication, chunk-fragmented Liger cross-entropy, and per-tensor optimizer launches. This submission optimizes the full training step across 8 targeted phases while keeping BF16 training semantics, gradient checkpointing (`use_reentrant: true`), and zero kit modifications intact:

1. **Pure-Triton Mamba-2 SSD & Fused Mixer Core (`halo/kernels/mamba2_ssd.py`, `halo/kernels/rms_norm_gated.py`, `halo/models/families/nemotron_h.py`):** Replaces eager FP32 einsum scans with Tensor Core Triton forward/backward kernels (FP64 cumulative decay, fused `ddA`, group-shared `C @ B^T` reuse off `save_for_backward`, in-kernel `seq_idx` isolation), single-pass fused grouped gated RMSNorm backward, and a fused `_CausalConv1dMamba2SSDNorm` mixer core active on packed varlen batches.
2. **MoE Kernels & Dead-Tail GC Elision (`halo/kernels/fused_relu2.py`, `halo/kernels/fused_router_linear.py`, `halo/kernels/moe_permute.py`, `halo/kernels/moe_route_sort.py`, `halo/kernels/dead_recompute.py`, `halo/models/gradient_checkpointing.py`):** Adds pure-Triton fused `relu2` and BF16->FP32 router linear, replays MoE sort/router work across checkpointed Pass-2, elides zero-padding on padded hidden dims, and skips dead Pass-2 recompute tails on `Linear`, `Add`, and `MoEWeightedUnpermute` (guarded via `has_non_fsdp_hooks`).
3. **DeepEP Communication Overlap (`halo/distributed/expert_parallel/moe_layer/`, `halo/distributed/expert_parallel/deepep/dispatcher.py`):** Overlaps `combine` with shared-expert compute and prefetches `combine_backward` on a dedicated `comm_stream` ahead of checkpoint Pass-2 recompute at `>=2048` tokens (respecting `CUDA_DEVICE_MAX_CONNECTIONS=1`).
4. **FSDP2, Liger FLCE & Hopper Optimizer (`halo/distributed/fsdp.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/`):** Groups FSDP2 into param-bounded ZeRO-2 units with forward prefetch and stacked grad-norm `all_reduce`, wires sync-free chunked Liger FLCE forward/backward into `NemotronH`, and fuses Hopper multi-tensor `AdamWBF16` with deferred EP DP grad sync and `_foreach_*` balancing updates.

## Result

Measured with `compare.py run nemotron-3.5-lightning-sft-ep8 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2 --points all --repeats 3` on `8× NVIDIA H200` (`hopper-1.3.0`; full provenance in `competition/artifacts/result.json`):

- **Geometric mean across all 11 points (11/11 outside noise, all 7 correctness checks passed on every repeat):** **`6,448.8` -> `12,416.0 tokens/s/GPU`** (**`1.9253×`**, **`+92.53%`**).
- **Peak throughput & memory savings:** **`2.027×`** at `1024x32` (`8,030.1` -> `16,273.6`, `-6.6 GiB`), **`2.023×`** at `2048x20` (`8,096.3` -> `16,382.0`, `-8.0 GiB`), **`2.017×`** at `4096x11` (`8,015.8` -> `16,164.8`, `-8.8 GiB`), **`2.004×`** at `8192x6` (`7,837.8` -> `15,705.0`, **`-9.6 GiB`**), **`1.985×`** at `16384x3` (`7,609.5` -> `15,105.5`, **`-9.6 GiB`**), **`1.902×`** at `32768x1` (`7,196.5` -> `13,688.9`, `-6.5 GiB`), and **`1.687×`–`1.958×`** across batch-1 points (`1024x1` through `16384x1`).

## How to reproduce

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on an `8× NVIDIA H200` node from the repo root (single-point check, ~6 min cold including download and data build):

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 1024x32
```

Full 11-point, 3-repeat reference comparison:

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2 --points all --repeats 3
python scripts/benchmarks/reference/compare.py report <root>/results/nemotron-3.5-lightning-sft-ep8
```

## What it builds on

- Dao & Gu (2024), *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* (`arXiv:2405.21060`) for the Mamba-2 SSD chunked dual formulation.
- Halo 1.3.0 (White Circle) baseline Nemotron-H patches, Elastic DeepEP dispatcher, FSDP2 wrapper, `AdamWBF16`, and Liger-Kernel integration. All Triton kernels, fused mixer core, dead-tail GC elision, and async DeepEP overlap implementations are original.

## Limits

Benchmarked on `8× NVIDIA H200` (Hopper, SM 9.0); Blackwell and H100 timings were not directly measured. The fused Conv1d+SSD+Norm mixer core requires `total_proj % 16 == 0` and non-cached forward (`cache=None`, `attention_mask=None`), falling back to the standalone Triton SSD path otherwise. Async DeepEP combine overlap and `combine_backward` prefetch engage at `>=2048` tokens to avoid side-stream sync overhead at small batches (`1024x1`, `2048x1`), which remain partially bound by Python/autograd dispatch overhead.

## Acknowledgment

- Rules read and accepted by: `@0xBakeer`, 2026-12-02
