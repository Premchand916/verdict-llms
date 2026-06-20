"""Tests for the calibration engine — kappa must match sklearn exactly."""
import pytest
from sklearn.metrics import cohen_kappa_score

from verdict.calibration.engine import CalibrationEngine


PERFECT_AGREE = (["pass"] * 10 + ["fail"] * 10, ["pass"] * 10 + ["fail"] * 10)
RANDOM_50 = (
    ["pass", "fail", "pass", "pass", "fail", "pass", "fail", "fail", "pass", "pass"],
    ["pass", "pass", "fail", "pass", "fail", "fail", "fail", "pass", "pass", "fail"],
)
ALL_PASS = (["pass"] * 10, ["pass"] * 10)
THREE_CLASS = (
    ["A", "B", "C", "A", "B", "C", "A", "A", "B", "C"],
    ["A", "B", "C", "B", "A", "C", "A", "B", "B", "A"],
)


@pytest.mark.parametrize("judge_labels, human_labels", [PERFECT_AGREE, RANDOM_50, THREE_CLASS])
def test_kappa_matches_sklearn(judge_labels, human_labels):
    """Kappa must exactly match scikit-learn's cohen_kappa_score."""
    engine = CalibrationEngine()
    result = engine.calibrate(judge_labels, human_labels, dataset_id="test", judge_id="test_judge")
    expected = cohen_kappa_score(judge_labels, human_labels)
    assert abs(result.kappa - expected) < 1e-9, f"kappa={result.kappa} != sklearn={expected}"


def test_perfect_agreement_is_one():
    engine = CalibrationEngine()
    j, h = PERFECT_AGREE
    result = engine.calibrate(j, h)
    assert result.kappa == pytest.approx(1.0, abs=1e-6)
    assert result.verdict == "PASS"
    assert result.n_agreed == len(j)


def test_pass_fail_verdict():
    engine = CalibrationEngine(kappa_floor=0.6)
    # Low agreement — should fail
    j = ["pass", "pass", "pass", "pass", "pass", "pass", "pass", "pass", "pass", "pass"]
    h = ["fail", "fail", "fail", "fail", "fail", "pass", "pass", "fail", "fail", "fail"]
    result = engine.calibrate(j, h)
    assert result.verdict == "FAIL"
    assert result.kappa < 0.6


def test_ci_contains_kappa():
    engine = CalibrationEngine(seed=42)
    j, h = RANDOM_50
    result = engine.calibrate(j, h)
    # 95% CI should contain the point estimate
    assert result.ci_low <= result.kappa <= result.ci_high


def test_ci_is_deterministic():
    j, h = RANDOM_50
    r1 = CalibrationEngine(seed=42).calibrate(j, h)
    r2 = CalibrationEngine(seed=42).calibrate(j, h)
    assert r1.ci_low == r2.ci_low
    assert r1.ci_high == r2.ci_high


def test_low_confidence_flag():
    engine = CalibrationEngine()
    # Only 10 examples — should flag as low confidence
    j = ["pass"] * 7 + ["fail"] * 3
    h = ["pass"] * 6 + ["fail"] * 4
    result = engine.calibrate(j, h)
    assert result.low_confidence is True
    assert any("Low-confidence" in n for n in result.notes)


def test_per_class_stats():
    engine = CalibrationEngine()
    j = ["pass"] * 5 + ["fail"] * 5
    h = ["pass"] * 5 + ["fail"] * 5
    result = engine.calibrate(j, h)
    assert "pass" in result.per_class
    assert "fail" in result.per_class
    assert result.per_class["pass"]["precision"] == pytest.approx(1.0)
    assert result.per_class["fail"]["recall"] == pytest.approx(1.0)


def test_agreement_rate():
    engine = CalibrationEngine()
    j = ["pass", "fail", "pass", "fail", "pass"]
    h = ["pass", "fail", "fail", "fail", "pass"]  # 4/5 agree
    result = engine.calibrate(j, h)
    assert result.n_agreed == 4
    assert result.agreement_rate == pytest.approx(0.8)


def test_length_mismatch_raises():
    engine = CalibrationEngine()
    with pytest.raises(ValueError, match="Length mismatch"):
        engine.calibrate(["pass", "fail"], ["pass"])


def test_krippendorff_alpha_returns():
    engine = CalibrationEngine()
    j = ["pass"] * 5 + ["fail"] * 5
    h = ["pass"] * 5 + ["fail"] * 5
    result = engine.calibrate(j, h, compute_alpha=True)
    assert result.alpha is not None
    assert -1.0 <= result.alpha <= 1.0


def test_confusion_matrix_shape():
    engine = CalibrationEngine()
    j = ["pass", "fail", "pass"]
    h = ["pass", "pass", "fail"]
    result = engine.calibrate(j, h)
    n = len(result.classes)
    assert len(result.confusion_matrix) == n
    assert all(len(row) == n for row in result.confusion_matrix)
