"""SQLModel database models."""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from sqlmodel import JSON, Column, Field, SQLModel


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.utcnow()


class RaterType(str, Enum):
    human = "human"
    judge = "judge"


class JudgeTierEnum(str, Enum):
    L0 = "L0"
    L1 = "L1"
    L2 = "L2"


class EvalLevelEnum(str, Enum):
    outcome = "outcome"
    trajectory = "trajectory"
    component = "component"


class Example(SQLModel, table=True):
    """An eval example with prompt and candidate output(s)."""

    __tablename__ = "examples"

    id: str = Field(default_factory=_uuid, primary_key=True)
    dataset_id: str = Field(index=True)
    prompt: str
    candidate_a: str
    candidate_b: Optional[str] = None
    reference: Optional[str] = None
    metadata_: Optional[dict] = Field(default=None, sa_column=Column("metadata", JSON))
    created_at: datetime = Field(default_factory=_now)


class Label(SQLModel, table=True):
    """A human or judge label for an example."""

    __tablename__ = "labels"

    id: str = Field(default_factory=_uuid, primary_key=True)
    example_id: str = Field(index=True, foreign_key="examples.id")
    rater_id: str
    rater_type: RaterType
    value: str
    rationale: Optional[str] = None
    created_at: datetime = Field(default_factory=_now)


class Judgment(SQLModel, table=True):
    """A judge's verdict on an example."""

    __tablename__ = "judgments"

    id: str = Field(default_factory=_uuid, primary_key=True)
    example_id: str = Field(index=True, foreign_key="examples.id")
    judge_id: str
    tier: JudgeTierEnum
    score: str
    rationale: Optional[str] = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    created_at: datetime = Field(default_factory=_now)


class CalibrationRecord(SQLModel, table=True):
    """Calibration run result."""

    __tablename__ = "calibration_records"

    id: str = Field(default_factory=_uuid, primary_key=True)
    dataset_id: str = Field(index=True)
    judge_id: str
    kappa: float
    alpha: Optional[float] = None
    ci_low: float
    ci_high: float
    n_examples: int
    n_agreed: int
    verdict: str
    kappa_floor: float = 0.6
    per_class_json: Optional[dict] = Field(default=None, sa_column=Column("per_class", JSON))
    created_at: datetime = Field(default_factory=_now)


class BiasRecord(SQLModel, table=True):
    """Bias detection result."""

    __tablename__ = "bias_records"

    id: str = Field(default_factory=_uuid, primary_key=True)
    judge_id: str
    bias_type: str
    effect_size: float
    p_value: float
    n_pairs: int
    flag: str
    details_json: Optional[dict] = Field(default=None, sa_column=Column("details", JSON))
    created_at: datetime = Field(default_factory=_now)


class EvalRun(SQLModel, table=True):
    """An agent run — normalized trace."""

    __tablename__ = "eval_runs"

    id: str = Field(default_factory=_uuid, primary_key=True)
    agent_id: str
    dataset_id: Optional[str] = None
    outcome: Optional[str] = None
    steps_json: Optional[list] = Field(default=None, sa_column=Column("steps", JSON))
    created_at: datetime = Field(default_factory=_now)


class EvalResultRecord(SQLModel, table=True):
    """Result of an eval run at a given level."""

    __tablename__ = "eval_results"

    id: str = Field(default_factory=_uuid, primary_key=True)
    run_id: str = Field(index=True, foreign_key="eval_runs.id")
    level: EvalLevelEnum
    score: float
    detail_json: Optional[dict] = Field(default=None, sa_column=Column("detail", JSON))
    created_at: datetime = Field(default_factory=_now)
