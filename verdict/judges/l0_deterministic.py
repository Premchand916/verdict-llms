"""L0 deterministic judge — regex, JSON validity, tool-call checks."""
from __future__ import annotations

import json
import re
import time
from typing import Any

from verdict.judges.base import BaseJudge, JudgeOutput, JudgeTier


class DeterministicJudge(BaseJudge):
    """Zero-cost, zero-latency rule-based judge."""

    tier = JudgeTier.L0
    JUDGE_ID = "l0_deterministic"

    def __init__(self, rules: list[dict] | None = None) -> None:
        self._rules = rules or []

    async def judge(self, example_id: str, prompt: str, candidate: str, **kwargs: Any) -> JudgeOutput:
        t0 = time.perf_counter()
        score, rationale = self._evaluate(candidate, **kwargs)
        latency = (time.perf_counter() - t0) * 1000

        return JudgeOutput(
            example_id=example_id,
            judge_id=self.JUDGE_ID,
            tier=self.tier,
            score=score,
            rationale=rationale,
            latency_ms=latency,
            cost_usd=0.0,
        )

    def _evaluate(self, candidate: str, **kwargs: Any) -> tuple[str, str]:
        checks = []

        if kwargs.get("expect_json"):
            ok, reason = self._check_json(candidate)
            checks.append((ok, reason))

        if pattern := kwargs.get("regex_pattern"):
            ok = bool(re.search(pattern, candidate))
            checks.append((ok, f"regex {'matched' if ok else 'no match'}: {pattern}"))

        if required_tools := kwargs.get("required_tool_calls"):
            ok, reason = self._check_tool_calls(candidate, required_tools)
            checks.append((ok, reason))

        if min_len := kwargs.get("min_length"):
            ok = len(candidate.split()) >= min_len
            checks.append((ok, f"length {'ok' if ok else 'too short'} ({len(candidate.split())} words)"))

        if max_len := kwargs.get("max_length"):
            ok = len(candidate.split()) <= max_len
            checks.append((ok, f"length {'ok' if ok else 'too long'} ({len(candidate.split())} words)"))

        if not checks:
            return "pass", "No deterministic rules applied — passed by default"

        failures = [r for ok, r in checks if not ok]
        if failures:
            return "fail", "; ".join(failures)
        return "pass", "; ".join(r for _, r in checks)

    def _check_json(self, text: str) -> tuple[bool, str]:
        try:
            json.loads(text)
            return True, "valid JSON"
        except json.JSONDecodeError as e:
            return False, f"invalid JSON: {e}"

    def _check_tool_calls(self, text: str, required: list[str]) -> tuple[bool, str]:
        missing = [t for t in required if t not in text]
        if missing:
            return False, f"missing tool calls: {missing}"
        return True, f"all tool calls present: {required}"

    @classmethod
    def for_json(cls) -> "DeterministicJudge":
        return cls(rules=[{"type": "json"}])

    @classmethod
    def for_length(cls, min_words: int = 10, max_words: int = 500) -> "DeterministicJudge":
        return cls(rules=[{"type": "length", "min": min_words, "max": max_words}])
