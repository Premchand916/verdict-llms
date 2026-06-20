"""Judge orchestrator — routes examples through tiers, persists judgments."""
from __future__ import annotations

import asyncio
from typing import Any

from verdict.judges.base import BaseJudge, JudgeOutput, JudgeTier
from verdict.judges.l0_deterministic import DeterministicJudge
from verdict.store.db import get_db, init_db
from verdict.store.models import Judgment


class JudgeOrchestrator:
    """Routes examples to the cheapest capable judge tier."""

    def __init__(
        self,
        l0: DeterministicJudge | None = None,
        l1: BaseJudge | None = None,
        l2: BaseJudge | None = None,
        l2_sample_rate: float = 0.2,
        persist: bool = True,
        concurrency: int = 5,
    ) -> None:
        self.l0 = l0 or DeterministicJudge()
        self.l1 = l1
        self.l2 = l2
        self.l2_sample_rate = l2_sample_rate
        self.persist = persist
        self._semaphore = asyncio.Semaphore(concurrency)
        self._l2_counter = 0

    async def judge_example(
        self,
        example_id: str,
        prompt: str,
        candidate: str,
        force_tier: JudgeTier | None = None,
        **kwargs: Any,
    ) -> JudgeOutput:
        async with self._semaphore:
            output = await self._route(example_id, prompt, candidate, force_tier, **kwargs)

        if self.persist:
            self._save(output)
        return output

    async def judge_batch(
        self,
        examples: list[dict[str, Any]],
        force_tier: JudgeTier | None = None,
    ) -> list[JudgeOutput]:
        tasks = [
            self.judge_example(
                ex["id"],
                ex["prompt"],
                ex["candidate_a"],
                force_tier=force_tier,
                candidate_b=ex.get("candidate_b"),
                reference=ex.get("reference"),
                **ex.get("kwargs", {}),
            )
            for ex in examples
        ]
        return await asyncio.gather(*tasks)

    async def _route(
        self,
        example_id: str,
        prompt: str,
        candidate: str,
        force_tier: JudgeTier | None,
        **kwargs: Any,
    ) -> JudgeOutput:
        if force_tier == JudgeTier.L0:
            return await self.l0.judge(example_id, prompt, candidate, **kwargs)
        if force_tier == JudgeTier.L1 and self.l1:
            return await self.l1.judge(example_id, prompt, candidate, **kwargs)
        if force_tier == JudgeTier.L2 and self.l2:
            return await self.l2.judge(example_id, prompt, candidate, **kwargs)

        # Auto-routing: L0 first
        l0_out = await self.l0.judge(example_id, prompt, candidate, **kwargs)
        if kwargs.get("expect_json") or kwargs.get("regex_pattern"):
            return l0_out

        # L1 if available
        if self.l1:
            return await self.l1.judge(example_id, prompt, candidate, **kwargs)

        # L2 sampled
        if self.l2:
            self._l2_counter += 1
            if self._l2_counter % max(1, int(1 / self.l2_sample_rate)) == 0:
                return await self.l2.judge(example_id, prompt, candidate, **kwargs)

        return l0_out

    def _save(self, output: JudgeOutput) -> None:
        try:
            init_db()
            with get_db() as session:
                j = Judgment(
                    example_id=output.example_id,
                    judge_id=output.judge_id,
                    tier=output.tier.value,
                    score=output.score,
                    rationale=output.rationale,
                    latency_ms=output.latency_ms,
                    cost_usd=output.cost_usd,
                    prompt_tokens=output.prompt_tokens,
                    completion_tokens=output.completion_tokens,
                )
                session.add(j)
                session.commit()
        except Exception:
            pass
