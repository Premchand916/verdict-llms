"""LLM provider factory — create providers by name."""
from __future__ import annotations

from typing import Literal

from verdict.providers.base import BaseProvider

ProviderName = Literal["anthropic", "openai", "ollama", "groq"]


def get_provider(
    name: ProviderName,
    model: str | None = None,
    api_key: str | None = None,
    **kwargs,
) -> BaseProvider:
    """Instantiate a provider by name."""
    if name == "anthropic":
        from verdict.providers.anthropic_provider import AnthropicProvider, DEFAULT_MODEL

        return AnthropicProvider(api_key=api_key, model=model or DEFAULT_MODEL)
    elif name == "openai":
        from verdict.providers.openai_provider import OpenAIProvider, DEFAULT_MODEL

        return OpenAIProvider(api_key=api_key, model=model or DEFAULT_MODEL)
    elif name == "ollama":
        from verdict.providers.ollama_provider import OllamaProvider, DEFAULT_MODEL

        base_url = kwargs.get("base_url", "http://localhost:11434")
        return OllamaProvider(model=model or DEFAULT_MODEL, base_url=base_url)
    elif name == "groq":
        from verdict.providers.groq_provider import GroqProvider, DEFAULT_MODEL

        return GroqProvider(api_key=api_key, model=model or DEFAULT_MODEL)
    else:
        raise ValueError(f"Unknown provider: {name!r}. Choose from: anthropic, openai, ollama, groq")


class LLMFactory:
    """Registry of named provider instances."""

    def __init__(self) -> None:
        self._registry: dict[str, BaseProvider] = {}

    def register(self, alias: str, provider: BaseProvider) -> None:
        self._registry[alias] = provider

    def get(self, alias: str) -> BaseProvider:
        if alias not in self._registry:
            raise KeyError(f"Provider {alias!r} not registered. Call register() first.")
        return self._registry[alias]

    @classmethod
    def from_config(cls, config: dict) -> "LLMFactory":
        """Build a factory from a dict like {'claude': {'provider': 'anthropic', 'model': '...'}}."""
        factory = cls()
        for alias, cfg in config.items():
            provider = get_provider(
                cfg["provider"],
                model=cfg.get("model"),
                api_key=cfg.get("api_key"),
                **{k: v for k, v in cfg.items() if k not in ("provider", "model", "api_key")},
            )
            factory.register(alias, provider)
        return factory
