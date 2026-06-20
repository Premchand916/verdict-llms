"""Tests for bias lab — determinism and basic contract."""
import pytest

from verdict.bias.lab import BiasLab, BiasType
from verdict.judges.l0_deterministic import DeterministicJudge


@pytest.fixture
def sample_examples():
    return [
        {
            "id": f"ex{i}",
            "prompt": f"Question {i}?",
            "candidate_a": f"Answer {i} from model A, this is a complete answer.",
            "candidate_b": f"Answer {i} from model B, also complete.",
            "source_model": "claude" if i % 2 == 0 else "gpt",
        }
        for i in range(10)
    ]


@pytest.mark.asyncio
async def test_position_bias_returns_result(sample_examples):
    lab = BiasLab(seed=42)
    judge = DeterministicJudge()
    result = await lab.run_position_bias(judge, sample_examples)
    assert result.bias_type == BiasType.position
    assert isinstance(result.effect_size, float)
    assert isinstance(result.p_value, float)
    assert isinstance(result.flag, str)
    assert result.n_pairs > 0


@pytest.mark.asyncio
async def test_position_bias_deterministic(sample_examples):
    """Same seed must produce same result."""
    judge = DeterministicJudge()
    r1 = await BiasLab(seed=42).run_position_bias(judge, sample_examples)
    r2 = await BiasLab(seed=42).run_position_bias(judge, sample_examples)
    assert r1.effect_size == r2.effect_size
    assert r1.n_pairs == r2.n_pairs


@pytest.mark.asyncio
async def test_position_bias_empty_examples():
    lab = BiasLab()
    judge = DeterministicJudge()
    result = await lab.run_position_bias(judge, [])
    assert result.n_pairs == 0
    assert "Could not run" in result.flag


@pytest.mark.asyncio
async def test_verbosity_bias_returns_result(sample_examples):
    lab = BiasLab(seed=42)
    judge = DeterministicJudge()
    result = await lab.run_verbosity_bias(judge, sample_examples)
    assert result.bias_type == BiasType.verbosity
    assert result.n_pairs > 0
    assert isinstance(result.effect_size, float)


@pytest.mark.asyncio
async def test_self_enhancement_bias(sample_examples):
    lab = BiasLab(seed=42)
    judge = DeterministicJudge()
    result = await lab.run_self_enhancement_bias(
        judge, sample_examples, judge_model_family="claude", other_model_family="gpt"
    )
    assert result.bias_type == BiasType.self_enhancement
    # L0 judge gives same score to all, so effect should be ~0
    assert abs(result.effect_size) < 0.01


@pytest.mark.asyncio
async def test_bias_result_to_dict(sample_examples):
    lab = BiasLab(seed=42)
    judge = DeterministicJudge()
    result = await lab.run_position_bias(judge, sample_examples)
    d = result.to_dict()
    assert "bias_type" in d
    assert "effect_size" in d
    assert "p_value" in d
    assert "flag" in d
    assert "n_pairs" in d
