"""Groq provider (fast inference)."""
from __future__ import annotations

import os
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from verdict.providers.base import BaseProvider, LLMResponse

DEFAULT_MODEL = "llama-3.1-8b-instant"


class GroqProvider(BaseProvider):
    name = "groq"

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL) -> None:
        try:
            from groq import AsyncGroq
            self._client = AsyncGroq(api_key=api_key or os.getenv("GROQ_API_KEY"))
        except ImportError:
            self._client = None
            self._api_key = api_key or os.getenv("GROQ_API_KEY")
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
        if self._client is None:
            import httpx

            headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system or "You are a precise evaluation assistant."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            t = self._timer()
            async with httpx.AsyncClient(timeout=60.0) as client:
                with t:
                    resp = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
            content = data["choices"][0]["message"]["content"]
            in_tok = data["usage"]["prompt_tokens"]
            out_tok = data["usage"]["completion_tokens"]
        else:
            t = self._timer()
            with t:
                resp = await self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system or "You are a precise evaluation assistant."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            content = resp.choices[0].message.content or ""
            in_tok = resp.usage.prompt_tokens if resp.usage else 0
            out_tok = resp.usage.completion_tokens if resp.usage else 0

        return LLMResponse(
            content=content,
            model=self.model,
            provider=self.name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=t.ms,
            cost_usd=0.0,
        )
