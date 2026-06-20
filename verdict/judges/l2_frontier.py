"""L2 frontier judge — uses configurable LLM provider."""
from __future__ import annotations

from typing import Any, Literal

from verdict.judges.base import BaseJudge, JudgeOutput, JudgeTier
from verdict.judges.prompts import (
    JUDGE_SYSTEM_PROMPT,
    build_binary_prompt,
    build_pairwise_prompt,
    build_pointwise_prompt,
    parse_binary_response,
    parse_pairwise_response,
    parse_pointwise_response,
)
from verdict.providers.base import BaseProvider

JudgeMode = Literal["pairwise", "pointwise", "binary"]


class FrontierJudge(BaseJudge):
    """LLM-backed judge (L2). Wraps any BaseProvider."""

    tier = JudgeTier.L2

    def __init__(
        self,
        provider: BaseProvider,
        judge_id: str | None = None,
        mode: JudgeMode = "binary",
    ) -> None:
        self.provider = provider
        self.judge_id = judge_id or f"l2_{provider.name}"
        self.mode = mode

    async def judge(
        self,
        example_id: str,
        prompt: str,
        candidate: str,
        candidate_b: str | None = None,
        reference: str | None = None,
        **kwargs: Any,
    ) -> JudgeOutput:
        if self.mode == "pairwise" and candidate_b is not None:
            judge_prompt = build_pairwise_prompt(prompt, candidate, candidate_b, reference)
            parse_fn = parse_pairwise_response
        elif self.mode == "pointwise":
            judge_prompt = build_pointwise_prompt(prompt, candidate, reference)
            parse_fn = parse_pointwise_response
        else:
            judge_prompt = build_binary_prompt(prompt, candidate, reference)
            parse_fn = parse_binary_response

        resp = await self.provider.complete(
            prompt=judge_prompt,
            system=JUDGE_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=512,
        )

        score, rationale = parse_fn(resp.content)

        return JudgeOutput(
            example_id=example_id,
            judge_id=self.judge_id,
            tier=self.tier,
            score=score,
            rationale=rationale,
            latency_ms=resp.latency_ms,
            cost_usd=resp.cost_usd,
            prompt_tokens=resp.input_tokens,
            completion_tokens=resp.output_tokens,
            raw_response=resp.content,
        )
