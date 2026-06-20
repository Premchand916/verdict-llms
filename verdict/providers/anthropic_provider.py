"""Anthropic Claude provider."""
from __future__ import annotations

import os
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from verdict.providers.base import BaseProvider, LLMResponse

COST_PER_MTK = {
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-opus-4-8": {"input": 15.00, "output": 75.00},
}
DEFAULT_MODEL = "claude-haiku-4-5-20251001"


class AnthropicProvider(BaseProvider):
    name = "anthropic"

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL) -> None:
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("pip install anthropic") from e

        self._client = anthropic.AsyncAnthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.model = model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> LLMResponse:
        t = self._timer()
        with t:
            msg = await self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system or "You are a precise evaluation assistant.",
                messages=[{"role": "user", "content": prompt}],
            )

        content = msg.content[0].text if msg.content else ""
        in_tok = msg.usage.input_tokens
        out_tok = msg.usage.output_tokens
        cost_table = COST_PER_MTK.get(self.model, {"input": 3.0, "output": 15.0})
        cost = (in_tok * cost_table["input"] + out_tok * cost_table["output"]) / 1_000_000

        return LLMResponse(
            content=content,
            model=self.model,
            provider=self.name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=t.ms,
            cost_usd=cost,
        )
