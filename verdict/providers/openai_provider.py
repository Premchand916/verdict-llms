"""OpenAI provider."""
from __future__ import annotations

import os
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from verdict.providers.base import BaseProvider, LLMResponse

COST_PER_MTK = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 5.00, "output": 15.00},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
}
DEFAULT_MODEL = "gpt-4o-mini"


class OpenAIProvider(BaseProvider):
    name = "openai"

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL) -> None:
        try:
            from openai import AsyncOpenAI as _AsyncOpenAI
        except ImportError as e:
            raise ImportError("pip install openai") from e
        self._AsyncOpenAI = _AsyncOpenAI
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._client = None
        self.model = model

    def _get_client(self):
        if self._client is None:
            self._client = self._AsyncOpenAI(api_key=self._api_key or "placeholder")
        return self._client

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
            resp = await self._get_client().chat.completions.create(
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system or "You are a precise evaluation assistant."},
                    {"role": "user", "content": prompt},
                ],
            )

        content = resp.choices[0].message.content or ""
        in_tok = resp.usage.prompt_tokens if resp.usage else 0
        out_tok = resp.usage.completion_tokens if resp.usage else 0
        cost_table = COST_PER_MTK.get(self.model, {"input": 5.0, "output": 15.0})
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
