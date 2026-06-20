"""Base judge interface and data types."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class JudgeTier(str, Enum):
    L0 = "L0"
    L1 = "L1"
    L2 = "L2"


@dataclass
class JudgeConfig:
    judge_id: str
    tier: JudgeTier
    provider: str | None = None
    model: str | None = None
    prompt_template: str = "default"
    temperature: float = 0.0
    max_tokens: int = 512
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class JudgeOutput:
    example_id: str
    judge_id: str
    tier: JudgeTier
    score: str
    rationale: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_response: str = ""


class BaseJudge:
    tier: JudgeTier = JudgeTier.L0

    async def judge(self, example_id: str, prompt: str, candidate: str, **kwargs: Any) -> JudgeOutput:
        raise NotImplementedError
