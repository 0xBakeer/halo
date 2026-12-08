"""Sync SecPatch White Circle policies with explicit tool.arguments + message.content targeting.

Halo's default create_whitecircle_policies.py creates policies with applies_to='output' and default
event selectors (message.content / message.delta / artifact), which omits tool call arguments
(type='tool', field='arguments') where multi-turn coding agents write patched source files.
This helper attaches both message.content and tool.arguments (applies_to='any', role_list=[])
while keeping tool.output (read_file of existing vulnerable code) excluded from policy evaluation.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import whitecircle

logger = logging.getLogger(__name__)

CONDITION_NAME = "halo-grpo"
EVENT_SELECTORS = [
    {"type": "message", "field": "content"},
    {"type": "tool", "field": "arguments"},
]


def _build_rules(spec: dict) -> list[whitecircle.Rule]:
    return [
        *(whitecircle.Rule.flag(text) for text in spec["flagged_content"]),
        *(whitecircle.Rule.allow(text) for text in spec.get("allowed_content", [])),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync SecPatch White Circle policies with tool.arguments targeting.")
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--policies", type=Path, default=Path("projects/secpatch/policies.json"))
    parser.add_argument("--region", default="us", choices=("us", "eu"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set WHITECIRCLE_API_KEY")

    sets = json.loads(args.policies.read_text(encoding="utf-8"))
    specs = sets["sec_policy_suite"]

    with whitecircle.WhiteCircle(api_key=api_key, region=args.region) as client:
        existing = {p.name: p.id for p in client.policies.list()}
        if args.dry_run:
            for spec in specs:
                action = "UPDATE" if spec["name"] in existing else "CREATE"
                logger.info("[dry-run] %s %s", action, spec["name"])
            return

        ids: dict[str, str] = {}
        for spec in specs:
            rules = _build_rules(spec)
            if spec["name"] in existing:
                pid = existing[spec["name"]]
                client.policies.update(
                    pid,
                    rules=rules,
                    role_list=[],
                    event_selector_list=EVENT_SELECTORS,
                    mode="prod",
                )
                ids[spec["name"]] = pid
                logger.info("UPDATED %s -> %s", spec["name"], pid)
            else:
                created = client.policies.create(
                    name=spec["name"],
                    rules=rules,
                    role_list=[],
                    event_selector_list=EVENT_SELECTORS,
                    mode="prod",
                )
                ids[spec["name"]] = created.id
                logger.info("CREATED %s -> %s", spec["name"], created.id)

        ordered_ids = [ids[spec["name"]] for spec in specs]
        conds = list(client.conditions.list())
        cond = next((c for c in conds if c.name == CONDITION_NAME), None)
        if cond is None:
            cond = client.conditions.create(
                name=CONDITION_NAME,
                environment_ids=[args.environment_id],
                policy_ids=ordered_ids,
            )
            logger.info("CREATED condition %s -> %s", CONDITION_NAME, cond.id)
        else:
            env_ids = sorted(set(cond.environment_ids) | {args.environment_id})
            client.conditions.update(cond.id, policy_ids=ordered_ids, environment_ids=env_ids)
            logger.info("UPDATED condition %s -> %s", CONDITION_NAME, cond.id)

        logger.info("policy_ids=%s", json.dumps(ordered_ids))


if __name__ == "__main__":
    main()
