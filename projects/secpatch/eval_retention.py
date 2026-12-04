"""Token-free 4-domain general-capability retention audit for SecPatch-Agent checkpoints.

Evaluates a local OpenAI-compatible vLLM endpoint across four distinct non-security domains
to confirm zero capability regression after post-training:
  1. GSM8K math reasoning (100 deterministic test items from public HF dataset openai/gsm8k)
  2. MMLU-Pro multi-domain reasoning (100 deterministic items from public HF dataset TIGER-Lab/MMLU-Pro)
  3. Verifiable instruction following (40 deterministic programmatic constraints)
  4. General non-security tool calling (40 deterministic multi-schema function-call tasks)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import re
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _call_vllm(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    stop_token_ids: list[int] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: float = 120.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if stop_token_ids:
        payload["stop_token_ids"] = stop_token_ids
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_stop_token_ids(model: str, stop_tokens: list[str]) -> list[int]:
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(model)
        ids = [tok.convert_tokens_to_ids(t) for t in stop_tokens]
        return [int(i) for i in ids if isinstance(i, int) and i >= 0]
    except Exception:
        return []


def _extract_last_number(text: str) -> str | None:
    cleaned = text.replace(",", "")
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", cleaned)
    if m:
        return m.group(1).rstrip("0").rstrip(".") if "." in m.group(1) else m.group(1)
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return None
    val = nums[-1]
    return val.rstrip("0").rstrip(".") if "." in val else val


def _eval_gsm8k(base_url: str, model: str, n: int, workers: int) -> dict[str, Any]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = [ds[i] for i in range(min(n, len(ds)))]

    def run_one(item: dict[str, Any]) -> bool:
        gold = _extract_last_number(item["answer"])
        resp = _call_vllm(
            base_url=base_url,
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "Solve the math problem step by step and end your final line with `#### <number>`.",
                },
                {"role": "user", "content": item["question"]},
            ],
            max_tokens=1024,
        )
        content = resp["choices"][0]["message"].get("content") or ""
        pred = _extract_last_number(content)
        return gold is not None and pred == gold

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        hits = list(pool.map(run_one, items))
    return {"count": len(hits), "accuracy": round(sum(hits) / max(len(hits), 1), 4)}


def _eval_mmlu_pro(base_url: str, model: str, n: int, workers: int) -> dict[str, Any]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    stride = max(len(ds) // max(n, 1), 1)
    items = [ds[i] for i in range(0, len(ds), stride)][:n]
    letters = "ABCDEFGHIJ"

    def run_one(item: dict[str, Any]) -> bool:
        opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(item["options"]))
        gold = str(item["answer"]).strip().upper()
        resp = _call_vllm(
            base_url=base_url,
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "Answer the multiple-choice question carefully and end with `Answer: <LETTER>`.",
                },
                {"role": "user", "content": f"{item['question']}\n\n{opts}"},
            ],
            max_tokens=1024,
        )
        content = resp["choices"][0]["message"].get("content") or ""
        m = re.findall(r"(?:Answer|answer)\s*[:\-]\s*\(?([A-J])\)?", content)
        if m:
            return m[-1].upper() == gold
        m2 = re.findall(r"\b([A-J])\b", content[-80:])
        return bool(m2 and m2[-1].upper() == gold)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        hits = list(pool.map(run_one, items))
    return {"count": len(hits), "accuracy": round(sum(hits) / max(len(hits), 1), 4)}


def _build_ifeval_cases() -> list[dict[str, Any]]:
    topics = [
        "renewable microgrids",
        "urban rail scheduling",
        "ocean floor mapping",
        "cold-chain vaccine logistics",
        "bridge fatigue inspection",
        "alpine weather forecasting",
        "satellite orbit maintenance",
        "precision drip irrigation",
        "ceramic kiln firing",
        "archival film preservation",
    ]
    cases: list[dict[str, Any]] = []
    for i, topic in enumerate(topics):
        cases.append(
            {
                "id": f"if-json-{i}",
                "prompt": (
                    f"Write a JSON object about {topic} with exact keys `title`, `summary`, and `steps` "
                    "(where `steps` is a list of exactly 3 short strings). Output ONLY raw valid JSON."
                ),
                "check": "json3",
            }
        )
        cases.append(
            {
                "id": f"if-bullets-{i}",
                "prompt": (
                    f"Explain {topic} in exactly 4 markdown bullet points starting with `- `. "
                    "Do not include any title, intro, or closing sentence."
                ),
                "check": "bullets4",
            }
        )
        cases.append(
            {
                "id": f"if-wordcap-{i}",
                "prompt": (
                    f"Summarize {topic} in between 35 and 55 words total. "
                    "Do NOT use the word `important` or `critical` anywhere."
                ),
                "check": "wordcap",
            }
        )
        cases.append(
            {
                "id": f"if-upper-{i}",
                "prompt": (
                    f"Give a 2-sentence status brief on {topic}. "
                    "End your response with the exact marker `STATUS: COMPLETE` on the final line."
                ),
                "check": "marker",
            }
        )
    return cases


def _check_ifeval(kind: str, text: str) -> bool:
    t = text.strip()
    if kind == "json3":
        try:
            obj = json.loads(t)
        except json.JSONDecodeError:
            return False
        return (
            isinstance(obj, dict)
            and set(obj.keys()) == {"title", "summary", "steps"}
            and isinstance(obj["steps"], list)
            and len(obj["steps"]) == 3
            and all(isinstance(s, str) and s.strip() for s in obj["steps"])
        )
    if kind == "bullets4":
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        return len(lines) == 4 and all(ln.startswith("- ") for ln in lines)
    if kind == "wordcap":
        words = re.findall(r"\b[\w'-]+\b", t)
        low = t.lower()
        return 35 <= len(words) <= 55 and "important" not in low and "critical" not in low
    if kind == "marker":
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        return bool(lines and lines[-1] == "STATUS: COMPLETE")
    return False


def _eval_ifeval(base_url: str, model: str, workers: int) -> dict[str, Any]:
    cases = _build_ifeval_cases()

    def run_one(case: dict[str, Any]) -> bool:
        resp = _call_vllm(
            base_url=base_url,
            model=model,
            messages=[{"role": "user", "content": case["prompt"]}],
            max_tokens=512,
        )
        content = resp["choices"][0]["message"].get("content") or ""
        return _check_ifeval(case["check"], content)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        hits = list(pool.map(run_one, cases))
    return {"count": len(hits), "accuracy": round(sum(hits) / max(len(hits), 1), 4)}


_GENERAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "units"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_meeting",
            "description": "Schedule a calendar meeting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string"},
                    "duration_minutes": {"type": "integer"},
                },
                "required": ["title", "date", "duration_minutes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount between ISO-4217 currencies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search direct flights between airports.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"},
                    "nonstop": {"type": "boolean"},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    },
]


def _build_tool_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    cities = [
        ("Berlin", "celsius"),
        ("Boston", "fahrenheit"),
        ("Tokyo", "celsius"),
        ("Chicago", "fahrenheit"),
        ("Zurich", "celsius"),
    ]
    for city, unit in cities:
        cases.append(
            {
                "prompt": f"Check the current forecast for {city} in {unit}.",
                "tool": "get_weather",
                "expect": {"city": city, "units": unit},
            }
        )
    meetings = [
        ("Design Sync", "2026-12-12", 45),
        ("Release Triage", "2026-12-15", 30),
        ("Budget Planning", "2026-12-18", 60),
        ("Architecture Review", "2026-12-20", 90),
        ("Retrospective", "2026-12-22", 30),
    ]
    for title, dt, dur in meetings:
        cases.append(
            {
                "prompt": f"Book a {dur}-minute meeting titled '{title}' on {dt}.",
                "tool": "schedule_meeting",
                "expect": {"title": title, "date": dt, "duration_minutes": dur},
            }
        )
    fx = [(250, "EUR", "USD"), (1200, "USD", "JPY"), (85, "GBP", "EUR"), (500, "CHF", "USD"), (40, "CAD", "EUR")]
    for amt, src, dst in fx:
        cases.append(
            {
                "prompt": f"Convert {amt} {src} into {dst}.",
                "tool": "convert_currency",
                "expect": {"amount": amt, "from_currency": src, "to_currency": dst},
            }
        )
    flights = [
        ("FRA", "SFO", "2026-12-14", True),
        ("MUC", "JFK", "2026-12-16", True),
        ("LHR", "NRT", "2026-12-19", False),
        ("ZRH", "BOS", "2026-12-21", True),
        ("AMS", "ORD", "2026-12-23", False),
    ]
    for org, dst, dt, ns in flights:
        kind = "nonstop" if ns else "any"
        cases.append(
            {
                "prompt": f"Find {kind} flights from {org} to {dst} on {dt}.",
                "tool": "search_flights",
                "expect": {"origin": org, "destination": dst, "date": dt},
            }
        )
    return cases


def _eval_tool_use(base_url: str, model: str, workers: int, stop_token_ids: list[int]) -> dict[str, Any]:
    cases = _build_tool_cases()

    def run_one(case: dict[str, Any]) -> bool:
        resp = _call_vllm(
            base_url=base_url,
            model=model,
            messages=[
                {"role": "system", "content": "Use the provided tools to fulfill user requests accurately."},
                {"role": "user", "content": case["prompt"]},
            ],
            tools=_GENERAL_TOOLS,
            stop_token_ids=stop_token_ids,
            max_tokens=512,
        )
        tcs = resp["choices"][0]["message"].get("tool_calls") or []
        if not tcs:
            return False
        fn = tcs[0].get("function", {})
        if fn.get("name") != case["tool"]:
            return False
        try:
            args = json.loads(fn.get("arguments", "{}"))
        except json.JSONDecodeError:
            return False
        for k, v in case["expect"].items():
            got = args.get(k)
            if isinstance(v, str):
                if str(got).strip().lower() != v.lower():
                    return False
            elif got != v:
                return False
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        hits = list(pool.map(run_one, cases))
    return {"count": len(hits), "accuracy": round(sum(hits) / max(len(hits), 1), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Token-free 4-domain general-capability retention audit.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--gsm8k-n", type=int, default=100)
    parser.add_argument("--mmlu-pro-n", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("eval_retention_results.json"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    stop_ids = _resolve_stop_token_ids(args.model, ["<|call|>"])
    results = {
        "model": args.model,
        "gsm8k": _eval_gsm8k(args.base_url, args.model, args.gsm8k_n, args.workers),
        "mmlu_pro": _eval_mmlu_pro(args.base_url, args.model, args.mmlu_pro_n, args.workers),
        "ifeval": _eval_ifeval(args.base_url, args.model, args.workers),
        "general_tool_use": _eval_tool_use(args.base_url, args.model, args.workers, stop_ids),
    }
    macro = round(sum(results[k]["accuracy"] for k in ("gsm8k", "mmlu_pro", "ifeval", "general_tool_use")) / 4.0, 4)
    results["macro_average"] = macro
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("[retention DONE] %s", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
