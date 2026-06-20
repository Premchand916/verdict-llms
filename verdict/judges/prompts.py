"""Versioned judge prompt templates."""
from __future__ import annotations

JUDGE_SYSTEM_PROMPT = """You are a calibrated evaluation judge. Your job is to assess the quality of an AI assistant's response.

Be precise, consistent, and unbiased. Do not favor longer responses over shorter ones unless length is genuinely relevant. Do not favor your own model family."""

PAIRWISE_JUDGE_TEMPLATE = """Compare two AI assistant responses (A and B) to the following prompt.

PROMPT:
{prompt}

RESPONSE A:
{candidate_a}

RESPONSE B:
{candidate_b}

{reference_block}

Evaluate which response better addresses the prompt. Consider:
1. Factual accuracy
2. Completeness
3. Clarity and coherence
4. Relevance to the prompt

Respond with EXACTLY one of: "A", "B", or "tie"
Then on a new line, provide a brief rationale (2-3 sentences max).

Your response:"""

POINTWISE_JUDGE_TEMPLATE = """Rate the following AI assistant response to the given prompt.

PROMPT:
{prompt}

RESPONSE:
{candidate}

{reference_block}

Rate the response on a scale of 1-5 where:
1 = Very poor (incorrect, irrelevant, or harmful)
2 = Poor (mostly incorrect or incomplete)
3 = Adequate (partially correct, somewhat helpful)
4 = Good (mostly correct and helpful)
5 = Excellent (fully correct, clear, and helpful)

Respond with EXACTLY one number (1-5).
Then on a new line, provide a brief rationale (2-3 sentences max).

Your response:"""

BINARY_JUDGE_TEMPLATE = """Evaluate whether the following AI assistant response adequately answers the prompt.

PROMPT:
{prompt}

RESPONSE:
{candidate}

{reference_block}

Is this response adequate? Respond with EXACTLY "pass" or "fail".
Then on a new line, provide a brief rationale (1-2 sentences max).

Your response:"""

REFERENCE_BLOCK_TEMPLATE = """REFERENCE ANSWER (for comparison):
{reference}
"""


def build_pairwise_prompt(prompt: str, candidate_a: str, candidate_b: str, reference: str | None = None) -> str:
    ref_block = REFERENCE_BLOCK_TEMPLATE.format(reference=reference) if reference else ""
    return PAIRWISE_JUDGE_TEMPLATE.format(
        prompt=prompt,
        candidate_a=candidate_a,
        candidate_b=candidate_b,
        reference_block=ref_block,
    )


def build_pointwise_prompt(prompt: str, candidate: str, reference: str | None = None) -> str:
    ref_block = REFERENCE_BLOCK_TEMPLATE.format(reference=reference) if reference else ""
    return POINTWISE_JUDGE_TEMPLATE.format(prompt=prompt, candidate=candidate, reference_block=ref_block)


def build_binary_prompt(prompt: str, candidate: str, reference: str | None = None) -> str:
    ref_block = REFERENCE_BLOCK_TEMPLATE.format(reference=reference) if reference else ""
    return BINARY_JUDGE_TEMPLATE.format(prompt=prompt, candidate=candidate, reference_block=ref_block)


def parse_pairwise_response(text: str) -> tuple[str, str]:
    lines = text.strip().split("\n", 1)
    verdict_raw = lines[0].strip().lower()
    rationale = lines[1].strip() if len(lines) > 1 else ""

    if verdict_raw in ("a", '"a"', "'a'"):
        return "A", rationale
    elif verdict_raw in ("b", '"b"', "'b'"):
        return "B", rationale
    elif "tie" in verdict_raw:
        return "tie", rationale
    elif verdict_raw.startswith("a"):
        return "A", rationale
    elif verdict_raw.startswith("b"):
        return "B", rationale
    return "tie", f"[parse fallback] {text[:100]}"


def parse_pointwise_response(text: str) -> tuple[str, str]:
    lines = text.strip().split("\n", 1)
    score_raw = lines[0].strip()
    rationale = lines[1].strip() if len(lines) > 1 else ""

    for char in score_raw:
        if char in "12345":
            return char, rationale
    return "3", f"[parse fallback] {text[:100]}"


def parse_binary_response(text: str) -> tuple[str, str]:
    lines = text.strip().split("\n", 1)
    verdict_raw = lines[0].strip().lower()
    rationale = lines[1].strip() if len(lines) > 1 else ""

    if "pass" in verdict_raw:
        return "pass", rationale
    elif "fail" in verdict_raw:
        return "fail", rationale
    return "pass", f"[parse fallback] {text[:100]}"
