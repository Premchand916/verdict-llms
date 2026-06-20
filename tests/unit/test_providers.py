"""Tests for provider factory."""
import pytest

from verdict.providers.factory import LLMFactory, get_provider


def test_get_ollama_provider():
    p = get_provider("ollama")
    assert p.name == "ollama"
    assert hasattr(p, "complete")


def test_get_anthropic_provider():
    p = get_provider("anthropic")
    assert p.name == "anthropic"


def test_get_openai_provider():
    p = get_provider("openai")
    assert p.name == "openai"


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="Unknown provider"):
        get_provider("nonexistent_provider")


def test_factory_register_and_get():
    factory = LLMFactory()
    p = get_provider("ollama")
    factory.register("my_ollama", p)
    retrieved = factory.get("my_ollama")
    assert retrieved is p


def test_factory_get_missing_raises():
    factory = LLMFactory()
    with pytest.raises(KeyError):
        factory.get("nonexistent")


def test_factory_from_config():
    config = {
        "local": {"provider": "ollama", "model": "llama3.2:3b"},
    }
    factory = LLMFactory.from_config(config)
    p = factory.get("local")
    assert p.name == "ollama"
