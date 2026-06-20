"""L1 local judge — Ollama-backed small model."""
from __future__ import annotations

from typing import Any

from verdict.judges.base import BaseJudge, JudgeOutput, JudgeTier
from verdict.judges.l2_frontier import FrontierJudge
from verdict.providers.ollama_provider import OllamaProvider


class LocalJudge(BaseJudge):
    """Ollama-backed local judge (L1). Same interface as FrontierJudge."""

    tier = JudgeTier.L1

    def __init__(self, model: str = "llama3.2:3b", base_url: str = "http://localhost:11434", mode: str = "binary") -> None:
        self._provider = OllamaProvider(model=model, base_url=base_url)
        self._delegate = FrontierJudge(provider=self._provider, judge_id=f"l1_{model}", mode=mode)
        self._delegate.tier = JudgeTier.L1

    async def judge(self, example_id: str, prompt: str, candidate: str, **kwargs: Any) -> JudgeOutput:
        output = await self._delegate.judge(example_id, prompt, candidate, **kwargs)
        output.tier = JudgeTier.L1
        return output

    async def is_available(self) -> bool:
        return await self._provider.is_available()
