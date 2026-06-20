"""Tests for judge engines."""
import pytest

from verdict.judges.l0_deterministic import DeterministicJudge


@pytest.mark.asyncio
async def test_l0_default_pass():
    j = DeterministicJudge()
    out = await j.judge("ex1", "test prompt", "test candidate")
    assert out.score == "pass"
    assert out.tier.value == "L0"
    assert out.cost_usd == 0.0


@pytest.mark.asyncio
async def test_l0_json_valid():
    j = DeterministicJudge()
    out = await j.judge("ex1", "prompt", '{"key": "value"}', expect_json=True)
    assert out.score == "pass"


@pytest.mark.asyncio
async def test_l0_json_invalid():
    j = DeterministicJudge()
    out = await j.judge("ex1", "prompt", "not json at all", expect_json=True)
    assert out.score == "fail"
    assert "invalid JSON" in out.rationale


@pytest.mark.asyncio
async def test_l0_regex_match():
    j = DeterministicJudge()
    out = await j.judge("ex1", "prompt", "The answer is 42", regex_pattern=r"\d+")
    assert out.score == "pass"


@pytest.mark.asyncio
async def test_l0_regex_no_match():
    j = DeterministicJudge()
    out = await j.judge("ex1", "prompt", "no numbers here", regex_pattern=r"\d+")
    assert out.score == "fail"


@pytest.mark.asyncio
async def test_l0_min_length_pass():
    j = DeterministicJudge()
    out = await j.judge("ex1", "prompt", "word " * 20, min_length=10)
    assert out.score == "pass"


@pytest.mark.asyncio
async def test_l0_min_length_fail():
    j = DeterministicJudge()
    out = await j.judge("ex1", "prompt", "short", min_length=10)
    assert out.score == "fail"
    assert "too short" in out.rationale


@pytest.mark.asyncio
async def test_l0_tool_call_present():
    j = DeterministicJudge()
    out = await j.judge("ex1", "prompt", "called search_tool here", required_tool_calls=["search_tool"])
    assert out.score == "pass"


@pytest.mark.asyncio
async def test_l0_tool_call_missing():
    j = DeterministicJudge()
    out = await j.judge("ex1", "prompt", "no tools here", required_tool_calls=["search_tool"])
    assert out.score == "fail"
    assert "search_tool" in out.rationale


@pytest.mark.asyncio
async def test_l0_multiple_rules_fail():
    j = DeterministicJudge()
    out = await j.judge("ex1", "prompt", "hi", min_length=5, expect_json=True)
    assert out.score == "fail"
