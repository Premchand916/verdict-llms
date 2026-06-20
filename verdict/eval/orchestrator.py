"""Eval orchestrator — outcome, trajectory, and component-level evaluation."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EvalLevel(str, Enum):
    outcome = "outcome"
    trajectory = "trajectory"
    component = "component"


@dataclass
class EvalResult:
    run_id: str
    level: EvalLevel
    score: float
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "level": self.level.value,
            "score": round(self.score, 4),
            "detail": self.detail,
        }


class EvalOrchestrator:
    """Runs multi-level evaluation over a dataset / set of traces."""

    def __init__(self, judge=None, concurrency: int = 5) -> None:
        self.judge = judge
        self._sem = asyncio.Semaphore(concurrency)

    async def eval_outcome(
        self,
        examples: list[dict[str, Any]],
        dataset_id: str = "unknown",
    ) -> list[EvalResult]:
        """Outcome-level eval: did the agent/response achieve the goal?"""
        tasks = [self._eval_single_outcome(ex) for ex in examples]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [r for r in results if isinstance(r, EvalResult)]

    async def _eval_single_outcome(self, ex: dict[str, Any]) -> EvalResult:
        async with self._sem:
            run_id = ex.get("id", "unknown")
            prompt = ex.get("prompt", "")
            candidate = ex.get("candidate_a", ex.get("candidate", ""))
            reference = ex.get("reference")
            human_label = ex.get("human_label")

            if human_label is not None:
                score = 1.0 if human_label in ("pass", "1", "5", "A") else 0.0
                return EvalResult(
                    run_id=run_id,
                    level=EvalLevel.outcome,
                    score=score,
                    detail={"method": "human_label", "label": human_label},
                )

            if self.judge is not None:
                out = await self.judge.judge(run_id, prompt, candidate, reference=reference)
                score = 1.0 if out.score in ("pass", "A", "5") else 0.0
                return EvalResult(
                    run_id=run_id,
                    level=EvalLevel.outcome,
                    score=score,
                    detail={
                        "method": "judge",
                        "judge_score": out.score,
                        "rationale": out.rationale,
                    },
                )

            return EvalResult(
                run_id=run_id,
                level=EvalLevel.outcome,
                score=0.5,
                detail={"method": "no_judge", "note": "No judge configured"},
            )

    async def eval_trajectory(
        self,
        traces: list[dict[str, Any]],
    ) -> list[EvalResult]:
        """Trajectory-level eval: was the agent's path efficient and sound?"""
        results = []
        for trace in traces:
            run_id = trace.get("id", "unknown")
            steps = trace.get("steps", [])

            if not steps:
                results.append(
                    EvalResult(
                        run_id=run_id,
                        level=EvalLevel.trajectory,
                        score=0.0,
                        detail={"note": "No steps in trace"},
                    )
                )
                continue

            score, detail = self._score_trajectory(steps)
            results.append(EvalResult(run_id=run_id, level=EvalLevel.trajectory, score=score, detail=detail))

        return results

    def _score_trajectory(self, steps: list[dict]) -> tuple[float, dict]:
        n = len(steps)
        redundant = sum(1 for i, s in enumerate(steps) if steps[:i].count(s) > 0)
        errors = sum(1 for s in steps if s.get("status") == "error")
        tool_calls = sum(1 for s in steps if s.get("type") == "tool_call")
        unique_tools = len({s.get("tool") for s in steps if s.get("type") == "tool_call"})

        efficiency = 1.0 - (redundant / n) if n > 0 else 0.0
        error_rate = errors / n if n > 0 else 0.0
        score = max(0.0, efficiency - error_rate)

        return score, {
            "n_steps": n,
            "redundant_steps": redundant,
            "error_steps": errors,
            "tool_calls": tool_calls,
            "unique_tools": unique_tools,
            "efficiency": efficiency,
            "error_rate": error_rate,
        }

    async def eval_components(
        self,
        traces: list[dict[str, Any]],
    ) -> list[EvalResult]:
        """Component/span-level eval: which tool or sub-agent failed?"""
        results = []
        for trace in traces:
            run_id = trace.get("id", "unknown")
            steps = trace.get("steps", [])

            component_scores: dict[str, list[float]] = {}
            for step in steps:
                tool = step.get("tool", step.get("component", "unknown"))
                status = step.get("status", "ok")
                score = 0.0 if status == "error" else 1.0
                component_scores.setdefault(tool, []).append(score)

            if not component_scores:
                results.append(
                    EvalResult(
                        run_id=run_id,
                        level=EvalLevel.component,
                        score=1.0,
                        detail={"note": "No component data"},
                    )
                )
                continue

            per_component = {k: sum(v) / len(v) for k, v in component_scores.items()}
            overall = sum(per_component.values()) / len(per_component)
            failing = [k for k, v in per_component.items() if v < 0.5]

            results.append(
                EvalResult(
                    run_id=run_id,
                    level=EvalLevel.component,
                    score=overall,
                    detail={"per_component": per_component, "failing_components": failing},
                )
            )

        return results

    def aggregate(self, results: list[EvalResult]) -> dict[str, Any]:
        if not results:
            return {"mean_score": 0.0, "n": 0}

        scores = [r.score for r in results]
        return {
            "mean_score": round(sum(scores) / len(scores), 4),
            "n": len(scores),
            "pass_rate": round(sum(1 for s in scores if s >= 0.5) / len(scores), 4),
            "level": results[0].level.value if results else None,
        }
