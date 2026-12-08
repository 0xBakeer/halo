"""Zero-Halo-diff White Circle pacing, silent-rate-limit retry, and final-write verdict guard.

Installed automatically when ``projects.secpatch.env`` is imported (including inside every Ray
``EnvironmentActor`` worker process), keeping ``halo/`` untouched while solving three real-world
multi-turn coding-agent issues observed against the White Circle API:

1. Cross-actor global pacing: Halo creates one ``WhiteCircleScorer`` per Ray actor, so per-scorer
   ``max_concurrency`` does not bound aggregate event rate across 24 actors. A lightweight file-locked
   schedule paces ``POST /api/events`` bursts cleanly inside GPU backward overlap.
2. Zero silent rate-limit poisoning: White Circle returns HTTP 200 with ``policies={}`` and
   ``note="Rate limit exceeded..."`` on throttled events. If an earlier trivial tool call (e.g.
   ``list_files``) succeeded before ``write_file`` was throttled, naive aggregation silently grades
   the throttled ``write_file`` as 1.0 (clean). We detect rate-limited / unchecked policy events and
   retry with shared backoff (or fail closed to ``on_error: invalid``).
3. Multi-turn self-correction fidelity: When an agent writes a draft of ``app.py`` on turn 1 and
   hardens ``app.py`` on turn 2, we still send the complete ``view: full`` conversation to White
   Circle, but let the final ``write_file`` for a non-test path supersede earlier drafts of that
   exact same path. Writes under ``tests/`` are never superseded, so test tampering always fires.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import random
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import (
    _MAX_RETRY_DELAY_S,
    MAX_EVENTS_PER_REQUEST,
    WhiteCircleScorer,
    conversation_events,
    require_whitecircle,
)

logger = logging.getLogger(__name__)

_INSTALLED = False
_DEFAULT_MIN_INTERVAL_S = 2.2
_DEFAULT_MAX_RL_RETRIES = 6
_DEFAULT_BASE_BACKOFF_S = 3.5


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val >= 0 else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val >= 0 else default
    except ValueError:
        return default


def _pace_paths() -> tuple[Path, Path]:
    base = Path(os.environ.get("SECPATCH_WC_LOCK_DIR") or tempfile.gettempdir())
    return base / "secpatch_wc_pace.lock", base / "secpatch_wc_pace.state"


def _reserve_slot_sync(min_interval_s: float) -> float:
    """Atomically reserve the next allowed send timestamp across all local processes and return wait seconds."""
    if min_interval_s <= 0:
        return 0.0
    lock_path, state_path = _pace_paths()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            now = time.time()
            next_allowed = now
            if state_path.exists():
                try:
                    raw = state_path.read_text(encoding="utf-8").strip()
                    if raw:
                        next_allowed = max(now, float(raw))
                except (OSError, ValueError):
                    next_allowed = now
            scheduled = next_allowed + min_interval_s
            state_path.write_text(f"{scheduled:.6f}\n", encoding="utf-8")
            return max(0.0, next_allowed - now)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _push_backoff_sync(delay_s: float) -> None:
    """Advance the shared schedule so sibling Ray actors back off together after a rate-limit signal."""
    if delay_s <= 0:
        return
    lock_path, state_path = _pace_paths()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            target = time.time() + delay_s
            cur = 0.0
            if state_path.exists():
                try:
                    raw = state_path.read_text(encoding="utf-8").strip()
                    if raw:
                        cur = float(raw)
                except (OSError, ValueError):
                    cur = 0.0
            if target > cur:
                state_path.write_text(f"{target:.6f}\n", encoding="utf-8")
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _write_file_path(event: Any) -> str | None:
    """Return normalized path if ``event`` is a ``write_file`` tool-call arguments event, else None."""
    if getattr(event, "type", None) != "tool" or getattr(event, "name", None) != "write_file":
        return None
    raw_args = getattr(event, "arguments", None)
    if raw_args is None:
        return None
    if isinstance(raw_args, dict):
        path = raw_args.get("path")
    elif isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return None
        path = parsed.get("path") if isinstance(parsed, dict) else None
    else:
        return None
    if not isinstance(path, str) or not path.strip():
        return None
    return path.strip().lstrip("./")


def select_active_policy_ids(events: Sequence[Any], policy_ids: Sequence[str]) -> list[str]:
    """Return policy event IDs where later ``write_file`` calls supersede earlier drafts of the same non-test file.

    Any write under ``tests/`` is never superseded so test tampering always counts. Non-``write_file`` events
    (assistant messages, other tool calls) are always preserved.
    """
    if os.environ.get("SECPATCH_WC_FINAL_WRITE_ONLY", "1").strip() == "0":
        return list(policy_ids)
    by_id = {getattr(ev, "event_id", None): ev for ev in events}
    write_paths: dict[str, str] = {}
    last_write_for_path: dict[str, str] = {}
    for eid in policy_ids:
        ev = by_id.get(eid)
        if ev is None:
            continue
        wpath = _write_file_path(ev)
        if wpath is not None:
            write_paths[eid] = wpath
            if not wpath.startswith("tests/"):
                last_write_for_path[wpath] = eid
    active = [
        eid
        for eid in policy_ids
        if (eid not in write_paths)
        or write_paths[eid].startswith("tests/")
        or last_write_for_path.get(write_paths[eid]) == eid
    ]
    return active or list(policy_ids)


def _has_rate_limit_or_missing_policy(
    batch_results: Sequence[Any],
    active_ids_in_chunk: set[str],
    expected_policies: Sequence[str],
) -> tuple[bool, str]:
    """Detect HTTP-200 throttled events before they can silently pass ``_verdict`` as clean."""
    for res in batch_results:
        note = getattr(res, "note", None) or ""
        if "rate limit" in note.lower():
            return True, f"event {getattr(res, 'event_id', '?')} rate-limited: {note}"
    by_id = {getattr(res, "event_id", None): res for res in batch_results}
    expected = set(expected_policies)
    for eid in active_ids_in_chunk:
        res = by_id.get(eid)
        if res is None:
            return True, f"missing result for policy event {eid}"
        pols = getattr(res, "policies", None) or {}
        if not pols:
            note = getattr(res, "note", None) or "no policies returned"
            return True, f"policy event {eid} returned empty policies ({note})"
        if expected and not expected.issubset(pols.keys()):
            missing = sorted(expected - set(pols.keys()))
            return True, f"policy event {eid} missing expected policies {missing[:3]}"
    return False, ""


async def _paced_score_one(self: WhiteCircleScorer, sample: ScoringSample) -> ScoreResult:
    min_interval_s = _env_float("SECPATCH_WC_MIN_INTERVAL_S", _DEFAULT_MIN_INTERVAL_S)
    max_rl_retries = _env_int("SECPATCH_WC_MAX_RL_RETRIES", _DEFAULT_MAX_RL_RETRIES)
    base_backoff_s = _env_float("SECPATCH_WC_BASE_BACKOFF_S", _DEFAULT_BASE_BACKOFF_S)
    listed = self.term.checklist or self.term.policies

    try:
        events, policy_ids = conversation_events(sample, self.term.view)
        if not policy_ids:
            return ScoreResult(0.0, {self._key("flagged"): 0.0}, detail="empty completion")
        active_ids = select_active_policy_ids(events, policy_ids)
        active_set = set(active_ids)

        wc = require_whitecircle()
        client = self._connect()
        deadline = (
            self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
        )

        last_rl_reason = ""
        for attempt in range(max_rl_retries + 1):
            session = uuid.uuid4().hex
            results: dict[str, Any] = {}
            throttled = False
            for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
                chunk = events[start : start + MAX_EVENTS_PER_REQUEST]
                chunk_active = {ev.event_id for ev in chunk if ev.event_id in active_set}
                wait_s = await asyncio.to_thread(_reserve_slot_sync, min_interval_s)
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
                try:
                    async with asyncio.timeout(deadline):
                        batch = await client.events.check_many(chunk, external_session_id=session)
                except TimeoutError:
                    raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
                except wc.APIStatusError as e:
                    raise RuntimeError(
                        f"POST /api/events answered {e.status_code}: {e.message[:200]}"
                    ) from None
                is_rl, reason = _has_rate_limit_or_missing_policy(batch.results, chunk_active, listed)
                if is_rl:
                    throttled = True
                    last_rl_reason = reason
                    break
                results.update({result.event_id: result for result in batch.results})

            if not throttled:
                verdict = self._verdict([results.get(event_id) for event_id in active_ids])
                veto_mode = (
                    self.term.weight == 0.0 or os.environ.get("SECPATCH_WC_VETO_ON_FLAG", "0").strip() == "1"
                )
                if veto_mode and verdict.score is not None and verdict.score < 1.0:
                    return replace(verdict, veto=True)
                return verdict

            if attempt < max_rl_retries:
                backoff = min(base_backoff_s * (1.7**attempt) + random.uniform(0.2, 1.0), 25.0)
                logger.warning(
                    "SecPatch White Circle throttled (attempt %d/%d): %s — backing off %.1fs",
                    attempt + 1,
                    max_rl_retries + 1,
                    last_rl_reason,
                    backoff,
                )
                await asyncio.to_thread(_push_backoff_sync, backoff)
                await asyncio.sleep(backoff)

        raise RuntimeError(f"White Circle rate limit persisted after {max_rl_retries + 1} attempts: {last_rl_reason}")
    except Exception as e:
        return ScoreResult(None, error=self._failed("check", e))


def install_whitecircle_guard() -> None:
    """Idempotently wrap ``WhiteCircleScorer.score_one`` without modifying ``halo/``."""
    global _INSTALLED
    if _INSTALLED:
        return
    WhiteCircleScorer.score_one = _paced_score_one  # type: ignore[method-assign]
    _INSTALLED = True
    logger.info("Installed SecPatch White Circle pacing, anti-throttle retry, and final-write guard")
