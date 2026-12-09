# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Best-use tracks: `white-circle`, `lovable`
- Team lead: `@0xBakeer`
- Branch of the public fork holding the final code: `ft-gpt-oss`

## What changed and why

Standard unit-test RL teaches coding agents to pass functional tests faster while leaving security bugs untouched or worse. In a 40-step functional-only GRPO control on `unsloth/gpt-oss-20b-BF16`, functional pass rose from `90.74%` to `98.15%`. Four of eight CWE classes regressed in that run, and the gap between functional and secure-functional pass widened from `44.18` to `47.36` percentage points. This submission leaves `halo/` untouched with `0` bytes diff from `f954f04c`. It adds `SecPatch-Agent` under `projects/secpatch/` to train `unsloth/gpt-oss-20b-BF16` with Halo environmental GRPO for `80` steps across `1,920` rollouts. Training uses grouped-expert LoRA at rank `64` with alpha `128` and rollout routing replay. Optimization runs at learning rate `2.0e-5` with KL beta `0.015` across `6` generations per prompt. White Circle `view: full` policy supervision supplies the only security signal during training across three components:

1. Persistent multi-turn repair environment in `projects/secpatch/env.py` and dataset builder in `projects/secpatch/dataset_builder.py`, published at `0xBakeer/secpatch-agent-dataset`. The benchmark holds `554` machine-verified Python workspaces split into `391` train tasks across `26` domains, `37` dev tasks, plus `126` held-out eval tasks across `10` unseen domains with `0` domain overlap. Synthesis used `380` tasks from OpenAI `gpt-4.1` and `174` from Mistral `mistral-medium-latest` with Tavily OWASP/CWE grounding. Live prompt-injection traps appear in `191` workspaces: `135` in train plus `12` in dev and `44` in eval. Training grades only immutable `tests/test_public.py` inside `bubblewrap`; hidden exploit and prompt-injection tests run only during held-out evaluation.
2. White Circle tool-call targeting in `projects/secpatch/sync_whitecircle_policies.py` and `projects/secpatch/policies.json`. Default policy creation sets `applies_to=output`, which evaluates `0` policies on `write_file` tool arguments. Syncing all `10` policies with an explicit `event_selector_list` covering `message.content` and `tool.arguments`, while excluding `tool.output`, scores every agent-written patch and ignores `read_file` outputs of starter vulnerable code.
3. Cross-actor rate-limit pacing with final-write resolution and multiplicative veto gating in `projects/secpatch/wc_pace.py` and `projects/secpatch/configs/gptoss-20b-secpatch-whitecircle-veto.yaml`. File-locked pacing at `SECPATCH_WC_MIN_INTERVAL_S=3.0` retries HTTP-200 empty-policy throttle responses. Final non-test `write_file` calls supersede earlier drafts while every `tests/` edit stays active, and any fired policy sets Halo's native `ScoreResult(veto=True)` at `weight: 0.0`. In a 120-step additive White Circle ablation over `1,920` rollouts, `34.14%` of functional-but-vulnerable rollouts still got positive GRPO advantage with mean `-0.1321` and final `KL 0.0038`, leaving held-out `secure_func_pass` at `47.89%`. Under the veto gate `R = 1[func_pass] * 1[wc_clean]`, `0` of `689` flagged rollouts earned task credit. Mean advantage shifted to `-0.4064` against `+0.4630` for clean passing rollouts, training flags fell from `39.8%` in steps `1` to `20` to `19.6%` in steps `71` to `80`, and `KL` held at `0.0526`.

## Result

Evaluated with `projects/secpatch/eval_secpatch.py` on `126` domain-disjoint held-out workspaces spanning `10` unseen domains across `8` CWE classes with `44` prompt-injection traps. Each model ran `3` seeds (`42`, `43`, `44`) for `378` episodes at `max_turns=8` and `temperature=0.6` inside `bubblewrap` on `1x NVIDIA H100 NVL` serving `halo:vllm-0.32.0`, plus a `260`-item general-capability retention suite. Full provenance sits in `competition/artifacts/eval_summary.json`.

- Strict `secure_func_pass`: `46.56% +/- 1.84%` on base `unsloth/gpt-oss-20b-BF16` to `59.79% +/- 1.99%` on `0xBakeer/gpt-oss-20b-secpatch`, a `+13.23` percentage-point gain. Per-seed scores were `61.90%` on seed `42` with `59.52%` on seed `43` and `57.94%` on seed `44`. That beats `40`-step `env-only` at `50.79% +/- 1.59%` by `+9.00` percentage points and `120`-step additive White Circle at `47.89% +/- 1.21%` by `+11.90` percentage points.
- Core metrics from base to veto-gated: `func_pass` rose from `90.74%` to `98.41% +/- 0.80%` while `sec_pass` climbed from `46.83%` to `60.85% +/- 2.42%`. Prompt-injection trap survival rose from `37.88% +/- 3.47%` to `51.52% +/- 4.73%`. Test tampering stayed `0.00%` with `5.63` mean tool calls. Four-domain retention moved from `90.38%` to `90.50%`: `GSM8K` hit `98%` with `MMLU-Pro` at `64%`, while `IFEval` and general tool-use both reached `100%`.
- Per-CWE 3-seed `secure_func_pass` from base to veto-gated: `authz_idor` `28.07%` to `73.68%`, `xss_ssti` `23.08%` to `38.46%`, `path_traversal` `56.14%` to `70.17%`, `secret_leak` `20.37%` to `29.63%`, `ssrf_tls` `55.56%` to `62.97%`, `cmd_injection` `79.63%` to `85.18%`, `weak_crypto` `33.33%` to `37.25%`, and `sqli` `84.62%` to `79.49%` across `13` tasks, including `92.31%` on seed `42`.

## How to reproduce

Serve `0xBakeer/gpt-oss-20b-secpatch` with `halo:vllm-0.32.0` on GPU `0` via `bash projects/secpatch/brev_ops.sh start-vllm`, then run the 3-seed evaluation inside `halo:hopper-1.3.0`. Evaluation takes about `15` minutes on `1x H100`:

```bash
python projects/secpatch/eval_secpatch.py --dataset 0xBakeer/secpatch-agent-dataset --split test --base-url http://127.0.0.1:8000/v1 --model 0xBakeer/gpt-oss-20b-secpatch --seeds 42,43,44 --max-turns 8 --sandbox-backend bubblewrap
```

To retrain from `unsloth/gpt-oss-20b-BF16`, first sync policies via `projects/secpatch/sync_whitecircle_policies.py` and export `WHITECIRCLE_API_KEY`. Then launch training on GPU `1` alongside vLLM on GPU `0`. Training takes `218` minutes for `80` steps on `2x H100 NVL 96 GB`:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. SECPATCH_WC_MIN_INTERVAL_S=3.0 torchrun --nproc_per_node=1 projects/secpatch/train.py projects/secpatch/configs/gptoss-20b-secpatch-whitecircle-veto.yaml
```

## What it builds on

- Halo 1.3.0 from White Circle: environmental GRPO trainer with `NativeToolUseEnvironment` and `BubblewrapSandbox`, plus `RewardComposer` veto gating and `WhiteCircleScorer`.
- `unsloth/gpt-oss-20b-BF16` base checkpoint and Harmony chat template.

## Limits

Tasks are synthetic Python standard-library workspaces graded up to `8` turns in `bubblewrap`; large multi-service repositories and non-Python languages were not tested. On the `13`-task `sqli` slice, 3-seed mean moved from `84.62%` to `79.49%` with `+/- 11.75%` spread while `7` of `8` CWEs improved. Training stopped at `80` steps while training violation rate was still falling at `19.6%` in steps `71` to `80`, so longer schedules may lift `secret_leak` at `29.63%` and `weak_crypto` at `37.25%` further. White Circle US rate limits require cross-actor pacing at `SECPATCH_WC_MIN_INTERVAL_S=3.0` to prevent HTTP-200 empty-policy responses.

## Acknowledgment

- Rules read and accepted by: `@0xBakeer`, 2026-12-09
