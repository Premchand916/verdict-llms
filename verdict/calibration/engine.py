"""Calibration engine — Cohen's kappa, Krippendorff's alpha, bootstrap CIs."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*A single label was found.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*only one label in common.*")


@dataclass
class CalibrationResult:
    dataset_id: str
    judge_id: str
    kappa: float
    alpha: float | None
    ci_low: float
    ci_high: float
    n_examples: int
    n_agreed: int
    verdict: str
    kappa_floor: float
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    low_confidence: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def agreement_rate(self) -> float:
        return self.n_agreed / self.n_examples if self.n_examples > 0 else 0.0

    @property
    def ci_width(self) -> float:
        return self.ci_high - self.ci_low

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "judge_id": self.judge_id,
            "kappa": round(self.kappa, 4),
            "alpha": round(self.alpha, 4) if self.alpha is not None else None,
            "ci_low": round(self.ci_low, 4),
            "ci_high": round(self.ci_high, 4),
            "ci_width": round(self.ci_width, 4),
            "n_examples": self.n_examples,
            "n_agreed": self.n_agreed,
            "agreement_rate": round(self.agreement_rate, 4),
            "verdict": self.verdict,
            "kappa_floor": self.kappa_floor,
            "per_class": self.per_class,
            "confusion_matrix": self.confusion_matrix,
            "classes": self.classes,
            "low_confidence": self.low_confidence,
            "notes": self.notes,
        }


class CalibrationEngine:
    """Compute inter-rater agreement statistics between a judge and human labels."""

    LOW_CONFIDENCE_N = 50
    DEFAULT_KAPPA_FLOOR = 0.6
    BOOTSTRAP_N = 1000

    def __init__(self, kappa_floor: float = DEFAULT_KAPPA_FLOOR, seed: int = 42) -> None:
        self.kappa_floor = kappa_floor
        self.rng = np.random.RandomState(seed)

    def calibrate(
        self,
        judge_labels: list[str],
        human_labels: list[str],
        dataset_id: str = "unknown",
        judge_id: str = "unknown",
        compute_alpha: bool = True,
    ) -> CalibrationResult:
        """Compute full calibration scorecard."""
        if len(judge_labels) != len(human_labels):
            raise ValueError(
                f"Length mismatch: judge={len(judge_labels)}, human={len(human_labels)}"
            )

        n = len(judge_labels)
        notes = []

        if n < self.LOW_CONFIDENCE_N:
            notes.append(f"Low-confidence result: only {n} examples (target ≥ {self.LOW_CONFIDENCE_N})")

        kappa = self._cohen_kappa(judge_labels, human_labels)
        ci_low, ci_high = self._bootstrap_ci(judge_labels, human_labels)
        alpha = self._krippendorff_alpha(judge_labels, human_labels) if compute_alpha else None

        classes = sorted(set(judge_labels) | set(human_labels))
        n_agreed = sum(j == h for j, h in zip(judge_labels, human_labels))
        per_class = self._per_class_stats(judge_labels, human_labels, classes)
        confusion = self._confusion_matrix(judge_labels, human_labels, classes)

        verdict = "PASS" if kappa >= self.kappa_floor else "FAIL"
        if kappa >= 0.8:
            notes.append("Excellent agreement (κ ≥ 0.80)")
        elif kappa >= 0.6:
            notes.append("Substantial agreement (κ ≥ 0.60) — meets trust floor")
        elif kappa >= 0.4:
            notes.append("Moderate agreement (κ ≥ 0.40) — below trust floor, use cautiously")
        else:
            notes.append("Poor agreement (κ < 0.40) — judge is unreliable, do not use in CI")

        return CalibrationResult(
            dataset_id=dataset_id,
            judge_id=judge_id,
            kappa=kappa,
            alpha=alpha,
            ci_low=ci_low,
            ci_high=ci_high,
            n_examples=n,
            n_agreed=n_agreed,
            verdict=verdict,
            kappa_floor=self.kappa_floor,
            per_class=per_class,
            confusion_matrix=confusion,
            classes=classes,
            low_confidence=n < self.LOW_CONFIDENCE_N,
            notes=notes,
        )

    def _cohen_kappa(self, rater_a: list[str], rater_b: list[str]) -> float:
        import math

        from sklearn.metrics import cohen_kappa_score

        try:
            k = cohen_kappa_score(rater_a, rater_b)
            if math.isnan(k):
                return 1.0 if rater_a == rater_b else 0.0
            return float(k)
        except ValueError:
            return 1.0 if rater_a == rater_b else 0.0

    def _bootstrap_ci(
        self,
        rater_a: list[str],
        rater_b: list[str],
        n_boot: int | None = None,
        alpha: float = 0.05,
    ) -> tuple[float, float]:
        from sklearn.metrics import cohen_kappa_score

        n_boot = n_boot or self.BOOTSTRAP_N
        n = len(rater_a)
        arr_a = np.array(rater_a)
        arr_b = np.array(rater_b)

        import math

        kappas = []
        for _ in range(n_boot):
            idx = self.rng.randint(0, n, size=n)
            sample_a = arr_a[idx].tolist()
            sample_b = arr_b[idx].tolist()
            try:
                k = cohen_kappa_score(sample_a, sample_b)
                if math.isnan(k):
                    kappas.append(1.0 if sample_a == sample_b else 0.0)
                else:
                    kappas.append(k)
            except ValueError:
                kappas.append(1.0 if sample_a == sample_b else 0.0)

        lo = float(np.percentile(kappas, 100 * alpha / 2))
        hi = float(np.percentile(kappas, 100 * (1 - alpha / 2)))
        return lo, hi

    def _krippendorff_alpha(self, rater_a: list[str], rater_b: list[str]) -> float | None:
        try:
            import krippendorff

            classes = sorted(set(rater_a) | set(rater_b))
            class_map = {c: i for i, c in enumerate(classes)}
            data = [
                [class_map[a] for a in rater_a],
                [class_map[b] for b in rater_b],
            ]
            return float(krippendorff.alpha(reliability_data=data, level_of_measurement="nominal"))
        except Exception:
            return None

    def _per_class_stats(
        self,
        predicted: list[str],
        actual: list[str],
        classes: list[str],
    ) -> dict[str, dict[str, float]]:
        result = {}
        for cls in classes:
            tp = sum(p == cls and a == cls for p, a in zip(predicted, actual))
            fp = sum(p == cls and a != cls for p, a in zip(predicted, actual))
            fn = sum(p != cls and a == cls for p, a in zip(predicted, actual))
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            result[cls] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": sum(a == cls for a in actual),
            }
        return result

    def _confusion_matrix(
        self, predicted: list[str], actual: list[str], classes: list[str]
    ) -> list[list[int]]:
        idx = {c: i for i, c in enumerate(classes)}
        n = len(classes)
        matrix = [[0] * n for _ in range(n)]
        for p, a in zip(predicted, actual):
            if p in idx and a in idx:
                matrix[idx[a]][idx[p]] += 1
        return matrix
