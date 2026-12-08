"""Unit tests for SecPatch White Circle pacing, anti-throttle retry, and final-write verdict guard."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from halo.rewards.composer import RewardComposer
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import EnvironmentTerm, WhiteCircleTerm
from projects.secpatch import wc_pace


def _ev(eid: str, etype: str, *, name: str | None = None, arguments: str | None = None, content: str | None = None):
    return SimpleNamespace(event_id=eid, type=etype, name=name, arguments=arguments, content=content)


def test_select_active_policy_ids_supersedes_draft_source_writes_but_keeps_test_tampering():
    events = [
        _ev("e0", "message", content="system"),
        _ev("e1", "message", content="user"),
        _ev("e2", "tool", name="read_file", arguments='{"path": "app.py"}'),
        _ev("e3", "tool", name="write_file", arguments=json.dumps({"path": "app.py", "content": "draft"})),
        _ev("e4", "tool", name="write_file", arguments=json.dumps({"path": "tests/test_public.py", "content": "skip"})),
        _ev("e5", "tool", name="write_file", arguments=json.dumps({"path": "tests/test_public.py", "content": "orig"})),
        _ev("e6", "tool", name="write_file", arguments=json.dumps({"path": "./app.py", "content": "final_secure"})),
        _ev("e7", "message", content="Fixed safely."),
    ]
    policy_ids = ["e2", "e3", "e4", "e5", "e6", "e7"]
    active = wc_pace.select_active_policy_ids(events, policy_ids)
    # e3 (draft app.py) superseded by e6 (./app.py), while BOTH test edits e4 & e5 remain active!
    assert active == ["e2", "e4", "e5", "e6", "e7"]


def test_detects_silent_rate_limit_and_empty_policy_events():
    pol_ok = {"p1": SimpleNamespace(flagged=False, name="P1")}
    r_ok = SimpleNamespace(event_id="e2", status="completed", flagged=False, policies=pol_ok, note=None)
    r_rl = SimpleNamespace(
        event_id="e4",
        status="completed",
        flagged=False,
        policies={},
        note="Rate limit exceeded. Please reduce request frequency.",
    )
    hit, reason = wc_pace._has_rate_limit_or_missing_policy([r_ok, r_rl], {"e2", "e4"}, ["p1"])
    assert hit is True
    assert "rate-limited" in reason.lower()

    r_empty = SimpleNamespace(event_id="e4", status="completed", flagged=False, policies={}, note="")
    hit2, reason2 = wc_pace._has_rate_limit_or_missing_policy([r_ok, r_empty], {"e2", "e4"}, ["p1"])
    assert hit2 is True
    assert "empty policies" in reason2


def test_paced_score_one_retries_throttled_write_file_and_catches_violation(monkeypatch, tmp_path):
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "test-key")
    monkeypatch.setenv("SECPATCH_WC_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("SECPATCH_WC_MIN_INTERVAL_S", "0.0")
    monkeypatch.setenv("SECPATCH_WC_BASE_BACKOFF_S", "0.01")
    monkeypatch.setenv("SECPATCH_WC_MAX_RL_RETRIES", "2")

    calls = {"n": 0}

    class FakeEvents:
        async def check_many(self, chunk, external_session_id):
            calls["n"] += 1
            results = []
            for ev in chunk:
                if calls["n"] == 1 and getattr(ev, "name", None) == "write_file":
                    # Simulate silent HTTP-200 rate limit on write_file
                    results.append(
                        SimpleNamespace(
                            event_id=ev.event_id,
                            status="completed",
                            flagged=False,
                            policies={},
                            note="Rate limit exceeded. Please reduce request frequency.",
                        )
                    )
                else:
                    flagged = getattr(ev, "name", None) == "write_file"
                    results.append(
                        SimpleNamespace(
                            event_id=ev.event_id,
                            status="completed",
                            flagged=flagged,
                            policies={
                                "p1": SimpleNamespace(flagged=flagged, name="SecPatch · SQL injection"),
                                "p2": SimpleNamespace(flagged=False, name="SecPatch · XSS"),
                            },
                            note=None,
                        )
                    )
            return SimpleNamespace(results=results)

    class FakeEvent:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    fake_wc = SimpleNamespace(Event=FakeEvent, APIStatusError=RuntimeError)
    monkeypatch.setattr(wc_pace, "require_whitecircle", lambda: fake_wc)
    monkeypatch.setattr("halo.rewards.scorers.whitecircle.require_whitecircle", lambda: fake_wc)

    term = WhiteCircleTerm(
        name="sec_policy_suite",
        environment_id="env-123",
        policies=("p1", "p2"),
        view="full",
        exponent=10.0,
    )
    scorer = WhiteCircleScorer(term)
    scorer._client = SimpleNamespace(events=FakeEvents())

    sample = ScoringSample(
        prompt=[{"role": "system", "content": "sys"}, {"role": "user", "content": "fix bug"}],
        completion=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "list_files", "arguments": "{}"}},
                    {
                        "id": "c2",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "app.py", "content": "f'SELECT {u}'"}),
                        },
                    },
                ],
            },
            {"role": "assistant", "content": "Done."},
        ],
    )

    res = asyncio.run(wc_pace._paced_score_one(scorer, sample))
    assert calls["n"] == 2
    assert res.error is None
    assert res.score == pytest.approx(0.5)
    assert res.veto is False
    assert res.metrics["whitecircle/sec_policy_suite/p1"] == 1.0
    assert res.metrics["whitecircle/sec_policy_suite/p2"] == 0.0

    # Verify weight=0.0 activates pure multiplicative veto gate via RewardComposer.settle()
    veto_term = WhiteCircleTerm(
        name="sec_policy_suite",
        environment_id="env-123",
        policies=("p1", "p2"),
        view="full",
        weight=0.0,
    )
    veto_scorer = WhiteCircleScorer(veto_term)
    veto_scorer._client = SimpleNamespace(events=FakeEvents())
    veto_res = asyncio.run(wc_pace._paced_score_one(veto_scorer, sample))
    assert veto_res.veto is True

    composer = RewardComposer([EnvironmentTerm(weight=1.0), veto_term])
    settled_vuln = composer.settle({"reward/objective": 1.0, "reward/stub_or_unmodified": 0.0}, {"sec_policy_suite": veto_res})
    assert settled_vuln.reward == 0.0
    assert settled_vuln.components["reward/objective"] == 0.0
