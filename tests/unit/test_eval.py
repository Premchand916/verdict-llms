"""Tests for eval orchestrator."""
import pytest

from verdict.eval.orchestrator import EvalLevel, EvalOrchestrator


@pytest.fixture
def sample_examples():
    return [
        {"id": f"ex{i}", "prompt": f"q{i}", "candidate_a": f"a{i}", "human_label": "pass" if i < 7 else "fail"}
        for i in range(10)
    ]


@pytest.fixture
def sample_traces():
    return [
        {
            "id": f"trace{i}",
            "steps": [
                {"type": "tool_call", "tool": "search", "status": "ok"},
                {"type": "tool_call", "tool": "parse", "status": "ok" if i < 7 else "error"},
                {"type": "response", "status": "ok"},
            ],
        }
        for i in range(5)
    ]


@pytest.mark.asyncio
async def test_outcome_eval(sample_examples):
    orch = EvalOrchestrator()
    results = await orch.eval_outcome(sample_examples)
    assert len(results) == 10
    for r in results:
        assert r.level == EvalLevel.outcome
        assert 0.0 <= r.score <= 1.0


@pytest.mark.asyncio
async def test_outcome_uses_human_label(sample_examples):
    orch = EvalOrchestrator()
    results = await orch.eval_outcome(sample_examples)
    pass_count = sum(1 for r in results if r.score == 1.0)
    assert pass_count == 7


@pytest.mark.asyncio
async def test_trajectory_eval(sample_traces):
    orch = EvalOrchestrator()
    results = await orch.eval_trajectory(sample_traces)
    assert len(results) == 5
    for r in results:
        assert r.level == EvalLevel.trajectory
        assert 0.0 <= r.score <= 1.0


@pytest.mark.asyncio
async def test_component_eval(sample_traces):
    orch = EvalOrchestrator()
    results = await orch.eval_components(sample_traces)
    assert len(results) == 5
    for r in results:
        assert r.level == EvalLevel.component
        assert "per_component" in r.detail or "note" in r.detail


@pytest.mark.asyncio
async def test_aggregate(sample_examples):
    orch = EvalOrchestrator()
    results = await orch.eval_outcome(sample_examples)
    summary = orch.aggregate(results)
    assert "mean_score" in summary
    assert "n" in summary
    assert "pass_rate" in summary
    assert summary["n"] == 10


@pytest.mark.asyncio
async def test_empty_aggregate():
    orch = EvalOrchestrator()
    summary = orch.aggregate([])
    assert summary["n"] == 0


def test_eval_result_to_dict():
    from verdict.eval.orchestrator import EvalResult

    r = EvalResult(run_id="x", level=EvalLevel.outcome, score=0.75, detail={"foo": "bar"})
    d = r.to_dict()
    assert d["run_id"] == "x"
    assert d["level"] == "outcome"
    assert d["score"] == 0.75
