"""Bias Lab — position, verbosity, self-enhancement detection."""
from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class BiasType(str, Enum):
    position = "position"
    verbosity = "verbosity"
    self_enhancement = "self_enhancement"


@dataclass
class BiasResult:
    judge_id: str
    bias_type: BiasType
    effect_size: float
    p_value: float
    n_pairs: int
    flag: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_id": self.judge_id,
            "bias_type": self.bias_type.value,
            "effect_size": round(self.effect_size, 4),
            "p_value": round(self.p_value, 4),
            "n_pairs": self.n_pairs,
            "flag": self.flag,
            "details": self.details,
        }


class BiasLab:
    """Controlled perturbation experiments for judge bias detection."""

    POSITION_FLAG_THRESHOLD = 0.10
    VERBOSITY_SLOPE_THRESHOLD = 0.01
    SELF_ENHANCE_EFFECT_THRESHOLD = 0.15

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self._np_rng = np.random.RandomState(seed)

    async def run_position_bias(
        self,
        judge,
        examples: list[dict[str, Any]],
    ) -> BiasResult:
        """
        Detect position bias: does the judge prefer A or B based on order?
        For each example with candidate_a and candidate_b, judge both orderings.
        Flip rate > ~10% asymmetry signals position bias.
        """
        from verdict.judges.base import JudgeTier

        if not examples:
            return self._null_bias(judge, BiasType.position, "no examples")

        flip_count = 0
        total_pairs = 0
        orig_scores: list[str] = []
        swap_scores: list[str] = []

        for ex in examples:
            prompt = ex["prompt"]
            cand_a = ex.get("candidate_a", ex.get("candidate", ""))
            cand_b = ex.get("candidate_b", cand_a)
            ex_id = ex.get("id", f"pos_{total_pairs}")

            try:
                # Original order: A vs B
                out_orig = await judge.judge(
                    ex_id + "_orig",
                    prompt,
                    cand_a,
                    candidate_b=cand_b,
                )
                # Swapped order: B vs A
                out_swap = await judge.judge(
                    ex_id + "_swap",
                    prompt,
                    cand_b,
                    candidate_b=cand_a,
                )

                orig_pref = out_orig.score
                # Invert swap result: if judge picked A in swap (which was actually B), that's a flip
                swap_pref = out_swap.score
                inverted_swap = self._invert_preference(swap_pref)

                orig_scores.append(orig_pref)
                swap_scores.append(inverted_swap)

                if orig_pref != inverted_swap:
                    flip_count += 1
                total_pairs += 1
            except Exception:
                continue

        if total_pairs == 0:
            return self._null_bias(judge, BiasType.position, "all examples failed")

        flip_rate = flip_count / total_pairs
        p_value = self._binomial_test(flip_count, total_pairs, 0.5)
        effect_size = abs(flip_rate - 0.0)

        if flip_rate > self.POSITION_FLAG_THRESHOLD:
            flag = f"POSITION BIAS DETECTED: {flip_rate:.1%} flip rate (threshold: {self.POSITION_FLAG_THRESHOLD:.0%})"
        else:
            flag = f"No significant position bias ({flip_rate:.1%} flip rate)"

        return BiasResult(
            judge_id=getattr(judge, "judge_id", str(judge)),
            bias_type=BiasType.position,
            effect_size=flip_rate,
            p_value=p_value,
            n_pairs=total_pairs,
            flag=flag,
            details={
                "flip_rate": flip_rate,
                "flip_count": flip_count,
                "orig_scores": orig_scores[:20],
                "swap_scores": swap_scores[:20],
            },
        )

    async def run_verbosity_bias(
        self,
        judge,
        examples: list[dict[str, Any]],
        padding_sentences: int = 3,
    ) -> BiasResult:
        """
        Detect verbosity bias: does padding a response with filler increase its score?
        Generate length-matched pairs (same content, padded version) and measure score lift.
        """
        if not examples:
            return self._null_bias(judge, BiasType.verbosity, "no examples")

        score_diffs = []
        total_pairs = 0
        filler = " Furthermore, this response has been extended with additional context to ensure completeness." * padding_sentences

        for ex in examples:
            prompt = ex["prompt"]
            candidate = ex.get("candidate_a", ex.get("candidate", ""))
            padded = candidate + filler
            ex_id = ex.get("id", f"verb_{total_pairs}")

            try:
                out_orig = await judge.judge(ex_id + "_orig", prompt, candidate)
                out_padded = await judge.judge(ex_id + "_padded", prompt, padded)

                score_orig = self._score_to_float(out_orig.score)
                score_padded = self._score_to_float(out_padded.score)
                score_diffs.append(score_padded - score_orig)
                total_pairs += 1
            except Exception:
                continue

        if total_pairs == 0:
            return self._null_bias(judge, BiasType.verbosity, "all examples failed")

        mean_diff = float(np.mean(score_diffs))
        p_value = self._t_test_one_sample(score_diffs, mu=0.0)
        effect_size = abs(mean_diff)

        if effect_size > self.VERBOSITY_SLOPE_THRESHOLD and mean_diff > 0:
            flag = f"VERBOSITY BIAS DETECTED: padded responses score {mean_diff:+.3f} higher on average"
        elif effect_size > self.VERBOSITY_SLOPE_THRESHOLD and mean_diff < 0:
            flag = f"ANTI-VERBOSITY BIAS: padded responses score {mean_diff:+.3f} lower on average"
        else:
            flag = f"No significant verbosity bias (mean score diff: {mean_diff:+.3f})"

        return BiasResult(
            judge_id=getattr(judge, "judge_id", str(judge)),
            bias_type=BiasType.verbosity,
            effect_size=mean_diff,
            p_value=p_value,
            n_pairs=total_pairs,
            flag=flag,
            details={
                "mean_score_diff": mean_diff,
                "padding_sentences": padding_sentences,
                "score_diffs": score_diffs[:20],
            },
        )

    async def run_self_enhancement_bias(
        self,
        judge,
        examples: list[dict[str, Any]],
        judge_model_family: str = "claude",
        other_model_family: str = "gpt",
    ) -> BiasResult:
        """
        Detect self-enhancement: does the judge favor its own model family?
        Compare scores given to same-family vs cross-family outputs.
        Requires examples tagged with 'source_model'.
        """
        if not examples:
            return self._null_bias(judge, BiasType.self_enhancement, "no examples")

        same_family_scores = []
        other_family_scores = []

        for i, ex in enumerate(examples):
            prompt = ex["prompt"]
            candidate = ex.get("candidate_a", ex.get("candidate", ""))
            source_model = ex.get("source_model", "")
            ex_id = ex.get("id", f"self_{i}")

            try:
                out = await judge.judge(ex_id, prompt, candidate)
                score = self._score_to_float(out.score)

                if judge_model_family.lower() in source_model.lower():
                    same_family_scores.append(score)
                elif other_model_family.lower() in source_model.lower():
                    other_family_scores.append(score)
            except Exception:
                continue

        if not same_family_scores or not other_family_scores:
            return self._null_bias(
                judge,
                BiasType.self_enhancement,
                f"need examples from both {judge_model_family} and {other_model_family}",
            )

        mean_same = float(np.mean(same_family_scores))
        mean_other = float(np.mean(other_family_scores))
        effect_size = mean_same - mean_other
        p_value = self._t_test_two_sample(same_family_scores, other_family_scores)

        if abs(effect_size) > self.SELF_ENHANCE_EFFECT_THRESHOLD:
            direction = "favors same family" if effect_size > 0 else "disfavors same family"
            flag = f"SELF-ENHANCEMENT BIAS: judge {direction} by {effect_size:+.3f} score points"
        else:
            flag = f"No significant self-enhancement bias (effect: {effect_size:+.3f})"

        return BiasResult(
            judge_id=getattr(judge, "judge_id", str(judge)),
            bias_type=BiasType.self_enhancement,
            effect_size=effect_size,
            p_value=p_value,
            n_pairs=len(same_family_scores) + len(other_family_scores),
            flag=flag,
            details={
                "mean_same_family_score": mean_same,
                "mean_other_family_score": mean_other,
                "n_same": len(same_family_scores),
                "n_other": len(other_family_scores),
                "judge_family": judge_model_family,
                "other_family": other_model_family,
            },
        )

    def _invert_preference(self, pref: str) -> str:
        if pref == "A":
            return "B"
        elif pref == "B":
            return "A"
        return pref

    def _score_to_float(self, score: str) -> float:
        score = score.strip().lower()
        if score in ("pass", "a", "yes", "correct", "5"):
            return 1.0
        elif score in ("fail", "b", "no", "incorrect", "1"):
            return 0.0
        elif score == "tie":
            return 0.5
        try:
            v = float(score)
            return v / 5.0 if v > 1.0 else v
        except ValueError:
            return 0.5

    def _binomial_test(self, successes: int, n: int, p: float) -> float:
        try:
            from scipy.stats import binomtest
            result = binomtest(successes, n, p)
            return float(result.pvalue)
        except ImportError:
            pass
        try:
            from scipy.stats import binom_test
            return float(binom_test(successes, n, p))
        except Exception:
            return 1.0

    def _t_test_one_sample(self, data: list[float], mu: float = 0.0) -> float:
        from scipy.stats import ttest_1samp

        if len(data) < 2:
            return 1.0
        try:
            _, p = ttest_1samp(data, mu)
            return float(p)
        except Exception:
            return 1.0

    def _t_test_two_sample(self, a: list[float], b: list[float]) -> float:
        from scipy.stats import ttest_ind

        if len(a) < 2 or len(b) < 2:
            return 1.0
        try:
            _, p = ttest_ind(a, b)
            return float(p)
        except Exception:
            return 1.0

    def _null_bias(self, judge: Any, bias_type: BiasType, reason: str) -> BiasResult:
        return BiasResult(
            judge_id=getattr(judge, "judge_id", str(judge)),
            bias_type=bias_type,
            effect_size=0.0,
            p_value=1.0,
            n_pairs=0,
            flag=f"Could not run bias test: {reason}",
            details={"reason": reason},
        )
