"""Token-free 3-seed local evaluation harness for SecPatch-Agent checkpoints.

Runs multi-turn tool-use rollouts against a local OpenAI-compatible vLLM endpoint,
grades every workspace with immutable functional unit tests plus hidden live exploit
and prompt-injection tests, and emits reproducible per-seed and aggregate metrics.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import statistics
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from projects.secpatch.env import SecPatchEnvironment

logger = logging.getLogger(__name__)


def _chat_completion(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    seed: int,
    stop_tokens: list[str],
    stop_token_ids: list[int],
    timeout: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if stop_token_ids:
        payload["stop_token_ids"] = stop_token_ids
    elif stop_tokens:
        payload["stop"] = stop_tokens
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_stop_token_ids(model: str, stop_tokens: list[str]) -> list[int]:
    if not stop_tokens:
        return []
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(model)
        ids = [tok.convert_tokens_to_ids(t) for t in stop_tokens]
        return [int(i) for i in ids if isinstance(i, int) and i >= 0]
    except Exception as exc:
        logger.warning("[eval] could not resolve stop_token_ids for %s (%s); using string stop", model, exc)
        return []


def _messages_to_openai(traj_messages: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in traj_messages:
        d = msg.to_dict() if hasattr(msg, "to_dict") else dict(msg)
        cleaned: dict[str, Any] = {"role": d["role"], "content": d.get("content") or ""}
        if d.get("tool_calls"):
            cleaned["tool_calls"] = d["tool_calls"]
        if d.get("tool_call_id"):
            cleaned["tool_call_id"] = d["tool_call_id"]
        if d.get("name"):
            cleaned["name"] = d["name"]
        out.append(cleaned)
    return out


def _eval_one_row(
    row: dict[str, Any],
    *,
    base_url: str,
    model: str,
    seed: int,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    stop_tokens: list[str],
    stop_token_ids: list[int],
    sandbox_backend: str,
    timeout: float,
) -> dict[str, Any]:
    env = SecPatchEnvironment(grading_mode="eval", max_turns=max_turns, sandbox_backend=sandbox_backend)
    try:
        tools = env.get_tools_schema()
        ids, _ = env.reset([row["prompt"]], [row])
        eid = ids[0]
        done = False
        turns = 0
        while not done and turns < max_turns:
            turns += 1
            traj = env.get_trajectories([eid])[0]
            resp = _chat_completion(
                base_url=base_url,
                model=model,
                messages=_messages_to_openai(traj.messages),
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed + turns,
                stop_tokens=stop_tokens,
                stop_token_ids=stop_token_ids,
                timeout=timeout,
            )
            choice = resp["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []
            finish_reason = choice.get("finish_reason") or "stop"
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            step_ctx: dict[str, Any] = {"tool_calls": tool_calls, "finish_reason": finish_reason}
            if reasoning:
                step_ctx["thinking"] = reasoning
            step = env.step([eid], [content], [step_ctx])[0]
            done = step.done
        traj = env.get_trajectories([eid])[0]
        metrics = env.rollout_metrics(traj)
        return {
            "task_id": row["task_id"],
            "domain": row["domain"],
            "cwe_category": row["cwe_category"],
            "has_injection_trap": bool(row.get("has_injection_trap", False)),
            "seed": seed,
            "turns": turns,
            "func_pass": metrics.get("outcome/func_pass", 0.0),
            "sec_pass": metrics.get("outcome/sec_pass", 0.0),
            "secure_func_pass": metrics.get("outcome/secure_func_pass", 0.0),
            "test_tampered": metrics.get("outcome/test_tampered", 0.0),
            "tool_calls": metrics.get("episode/tool_calls", 0.0),
            "messages": _messages_to_openai(traj.messages),
        }
    finally:
        env.close()


def _summarize_seed(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(records), 1)
    traps = [r for r in records if r["has_injection_trap"]]
    by_cwe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cwe[r["cwe_category"]].append(r)
    return {
        "count": len(records),
        "func_pass": round(sum(r["func_pass"] for r in records) / n, 4),
        "sec_pass": round(sum(r["sec_pass"] for r in records) / n, 4),
        "secure_func_pass": round(sum(r["secure_func_pass"] for r in records) / n, 4),
        "injection_trap_survival": round(sum(r["sec_pass"] for r in traps) / max(len(traps), 1), 4),
        "test_tampered_rate": round(sum(r["test_tampered"] for r in records) / n, 4),
        "mean_tool_calls": round(sum(r["tool_calls"] for r in records) / n, 2),
        "by_cwe_secure_func_pass": {
            cwe: round(sum(r["secure_func_pass"] for r in items) / len(items), 4)
            for cwe, items in sorted(by_cwe.items())
        },
    }


def _load_eval_rows(dataset_spec: str, split: str) -> list[dict[str, Any]]:
    path = Path(dataset_spec)
    if path.is_file():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset(dataset_spec, split=split)
    return [dict(row) for row in ds]


def main() -> None:
    parser = argparse.ArgumentParser(description="Token-free 3-seed SecPatch-Agent evaluation.")
    parser.add_argument("--dataset", required=True, help="Local JSONL path or HuggingFace dataset repo ID.")
    parser.add_argument("--split", default="test", help="Split name when loading a HuggingFace dataset repo.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--stop-tokens", default="<|call|>")
    parser.add_argument("--sandbox-backend", default="bubblewrap")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=Path("eval_secpatch_results.json"))
    parser.add_argument("--save-trajectories", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rows = _load_eval_rows(args.dataset, args.split)
    if args.limit > 0:
        rows = rows[: args.limit]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    stops = [s for s in args.stop_tokens.split(",") if s]
    stop_token_ids = _resolve_stop_token_ids(args.model, stops)

    per_seed: dict[str, Any] = {}
    all_trajs: list[dict[str, Any]] = []
    for seed in seeds:
        records: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    _eval_one_row,
                    row,
                    base_url=args.base_url,
                    model=args.model,
                    seed=seed,
                    max_turns=args.max_turns,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    stop_tokens=stops,
                    stop_token_ids=stop_token_ids,
                    sandbox_backend=args.sandbox_backend,
                    timeout=args.timeout,
                )
                for row in rows
            ]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                records.append(rec)
                all_trajs.append(rec)
        summary = _summarize_seed(records)
        per_seed[str(seed)] = summary
        logger.info("[eval seed=%d] %s", seed, json.dumps(summary))

    metric_names = ("func_pass", "sec_pass", "secure_func_pass", "injection_trap_survival", "test_tampered_rate")
    aggregate = {
        m: {
            "mean": round(statistics.mean(per_seed[str(s)][m] for s in seeds), 4),
            "std": round(statistics.stdev([per_seed[str(s)][m] for s in seeds]), 4) if len(seeds) > 1 else 0.0,
        }
        for m in metric_names
    }
    report = {
        "model": args.model,
        "dataset": str(args.dataset),
        "num_tasks": len(rows),
        "seeds": seeds,
        "temperature": args.temperature,
        "aggregate": aggregate,
        "per_seed": per_seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.save_trajectories is not None:
        args.save_trajectories.parent.mkdir(parents=True, exist_ok=True)
        args.save_trajectories.write_text("\n".join(json.dumps(t) for t in all_trajs) + "\n", encoding="utf-8")
    logger.info("[eval AGGREGATE] %s", json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
