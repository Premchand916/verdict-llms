"""Dataset loading and management utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dicts."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    records = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_csv(path: str | Path) -> list[dict[str, Any]]:
    """Load a CSV file into a list of dicts."""
    df = pd.read_csv(path)
    return df.to_dict("records")


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Auto-detect format and load dataset."""
    p = Path(path)
    if p.is_dir():
        for name in ("dataset.jsonl", "data.jsonl", "examples.jsonl"):
            candidate = p / name
            if candidate.exists():
                return load_jsonl(candidate)
        for name in ("dataset.csv", "data.csv", "examples.csv"):
            candidate = p / name
            if candidate.exists():
                return load_csv(candidate)
        raise FileNotFoundError(f"No dataset file found in directory: {path}")
    if p.suffix in (".jsonl", ".json"):
        return load_jsonl(p)
    if p.suffix == ".csv":
        return load_csv(p)
    raise ValueError(f"Unsupported format: {p.suffix}")


def extract_labels(
    examples: list[dict[str, Any]],
    label_field: str = "human_label",
) -> tuple[list[str], list[str]]:
    """Extract example IDs and human labels from a dataset."""
    ids = [ex["id"] for ex in examples if label_field in ex]
    labels = [ex[label_field] for ex in examples if label_field in ex]
    return ids, labels


def split_dataset(
    examples: list[dict[str, Any]],
    calibration_fraction: float = 0.6,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Split into calibration and test sets."""
    import random

    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)
    n_cal = int(len(shuffled) * calibration_fraction)
    return shuffled[:n_cal], shuffled[n_cal:]
