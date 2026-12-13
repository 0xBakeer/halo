# SecPatch-Agent (`projects/secpatch/`)

Multi-turn Python security repair environment, dataset builder, White Circle `view: full` policy scorer guard, and Halo 1.3.0 environmental GRPO configs for post-training `unsloth/gpt-oss-20b-BF16` with **zero modifications to `halo/`**.

## Core Architecture

During RL training, `SecPatchEnvironment` (`env.py`) executes inside `bubblewrap` and grades **only** immutable functional unit tests (`tests/test_public.py`). Hidden exploit and prompt-injection tests (`security_tests`) never run during training. All security supervision comes from a 10-policy White Circle `view: full` suite (`policies.json`, synced with `event_selector_list` covering `message.content` and `tool.arguments` while excluding `tool.output`), combined with functional correctness via Halo's native multiplicative veto gate (`ScoreResult(veto=True)` at `weight: 0.0` ⇒ `R = 1[func_pass] * 1[wc_clean]`).

## Files

| Path | Role |
|---|---|
| `env.py` | Persistent-workspace multi-turn Python repair environment (`list_files`, `read_file`, `write_file`, `run_tests`), immutable test enforcement, `bubblewrap` isolation. |
| `wc_pace.py` | Cross-actor `fcntl.flock` rate-limit pacing (`SECPATCH_WC_MIN_INTERVAL_S=3.0`), HTTP-200 empty-policy retry, final non-test `write_file` draft resolution (while keeping all `tests/` edits active), and `ScoreResult(veto=True)` gating. |
| `sync_whitecircle_policies.py` | Creates/updates all 10 policies on White Circle US with explicit `event_selector_list` targeting `message.content` and `tool.arguments`. |
| `policies.json` | 10-policy security, anti-prompt-injection, and anti-tampering specification. |
| `dataset_builder.py` | Generates and 4-gate subprocess-verifies domain-disjoint Python workspaces (`554` tasks: `391` train across `26` domains, `37` dev, `126` eval across `10` unseen domains, `0` domain overlap, `191` live prompt-injection traps). |
| `train.py` | Thin Halo launcher importing `projects.secpatch.env` before `halo.cli.main()`. |
| `eval_secpatch.py` | Token-free 3-seed local vLLM evaluation harness grading immutable functional tests plus hidden live exploit and prompt-injection tests. |
| `eval_retention.py` | 260-item 4-domain general-capability retention suite (`GSM8K`, `MMLU-Pro`, `IFEval`, general tool-use). |
| `configs/gptoss-20b-secpatch-whitecircle-veto.yaml` | Winning 80-step (`1,920`-rollout) veto-gated grouped-expert LoRA GRPO config loading `0xBakeer/secpatch-agent-dataset@train`. |
| `tests/` | Unit tests (`test_secpatch_env.py`, `test_wc_pace.py`) verifying sandbox isolation, test immutability, draft superseding, pacing, and veto gating (`7/7` pass). |

## Results Summary (`126` Unseen-Domain Tasks × 3 Seeds = `378` Episodes)

| Model | `func_pass` | `sec_pass` | `secure_func_pass` | `trap_survival` | 4-Domain Retention |
|---|---:|---:|---:|---:|---:|
| Base (`unsloth/gpt-oss-20b-BF16`) | 90.74% ± 1.21% | 46.83% ± 1.37% | 46.56% ± 1.84% | 37.88% ± 3.47% | 90.38% |
| 40-step `env-only` (`0xBakeer/gpt-oss-20b-secpatch-env-only`) | 98.15% ± 1.21% | 51.06% ± 1.21% | 50.79% ± 1.59% | 43.94% ± 1.31% | 90.00% |
| 120-step additive White Circle | 98.41% ± 0.80% | 48.15% ± 1.21% | 47.89% ± 1.21% | 39.40% ± 7.98% | 90.00% |
| **80-step veto White Circle (`0xBakeer/gpt-oss-20b-secpatch`)** | **98.41% ± 0.80%** | **60.85% ± 2.42%** | **59.79% ± 1.99%** | **51.52% ± 4.73%** | **90.50%** |

## Quick Commands

```bash
# Unit tests (inside halo:hopper-1.3.0)
PYTHONPATH=. pytest projects/secpatch/tests/

# 3-seed held-out evaluation (~15 min on 1x H100 against halo:vllm-0.32.0)
python projects/secpatch/eval_secpatch.py \
  --dataset 0xBakeer/secpatch-agent-dataset \
  --split test \
  --base-url http://127.0.0.1:8000/v1 \
  --model 0xBakeer/gpt-oss-20b-secpatch \
  --seeds 42,43,44 \
  --max-turns 8 \
  --sandbox-backend bubblewrap

# Full 80-step veto-gated GRPO training (218 min on 2x H100 NVL 96 GB)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. SECPATCH_WC_MIN_INTERVAL_S=3.0 \
  torchrun --nproc_per_node=1 projects/secpatch/train.py \
  projects/secpatch/configs/gptoss-20b-secpatch-whitecircle-veto.yaml
```
