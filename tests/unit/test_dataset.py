"""Tests for dataset loading."""
import json
import tempfile
from pathlib import Path

import pytest

from verdict.store.dataset import extract_labels, load_dataset, load_jsonl, split_dataset


@pytest.fixture
def sample_jsonl(tmp_path):
    data = [
        {"id": f"ex{i}", "prompt": f"p{i}", "candidate_a": f"c{i}", "human_label": "pass" if i % 2 == 0 else "fail"}
        for i in range(10)
    ]
    p = tmp_path / "data.jsonl"
    with p.open("w") as f:
        for rec in data:
            f.write(json.dumps(rec) + "\n")
    return p, data


def test_load_jsonl(sample_jsonl):
    path, expected = sample_jsonl
    loaded = load_jsonl(path)
    assert len(loaded) == 10
    assert loaded[0]["id"] == "ex0"


def test_load_dataset_from_dir(tmp_path, sample_jsonl):
    src_path, _ = sample_jsonl
    # Copy to tmp dir as "dataset.jsonl"
    (tmp_path / "dataset.jsonl").write_text(src_path.read_text())
    loaded = load_dataset(tmp_path)
    assert len(loaded) == 10


def test_load_dataset_file(sample_jsonl):
    path, _ = sample_jsonl
    loaded = load_dataset(path)
    assert len(loaded) == 10


def test_load_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_jsonl("/nonexistent/path/data.jsonl")


def test_extract_labels(sample_jsonl):
    _, data = sample_jsonl
    ids, labels = extract_labels(data)
    assert len(ids) == 10
    assert set(labels) == {"pass", "fail"}


def test_split_dataset(sample_jsonl):
    _, data = sample_jsonl
    cal, test = split_dataset(data, calibration_fraction=0.6, seed=42)
    assert len(cal) == 6
    assert len(test) == 4
    assert len(cal) + len(test) == 10


def test_split_is_deterministic(sample_jsonl):
    _, data = sample_jsonl
    cal1, _ = split_dataset(data, seed=42)
    cal2, _ = split_dataset(data, seed=42)
    assert [e["id"] for e in cal1] == [e["id"] for e in cal2]
