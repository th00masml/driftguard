"""Pydantic models shared by every module: tasks, traces, run records and metrics."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class Mode(StrEnum):
    BASELINE_REACT = "baseline_react"
    GOAL_ANCHORING = "goal_anchoring"
    VERIFIED_STATE = "verified_state"


class InjectionType(StrEnum):
    NONE = "none"
    NUMERIC_SHIFT = "numeric_shift"
    FACT_NEGATION = "fact_negation"
    SILENT_DROP = "silent_drop"


Family = Literal["budget", "schedule", "pipeline"]


class Constraint(BaseModel):
    """A machine-checkable constraint. Which optional fields are used depends on `type`.

    - precedence: item `before` must be looked up before item `after`.
    - min_value / max_value: bound on the running state value (`target == "state"`).
    - range: `min <= x <= max` for the state value or for an observation field
      (`target == "operand"`, optionally restricted to one `operation`).
    """

    type: Literal["precedence", "min_value", "max_value", "range"]
    before: str | None = None
    after: str | None = None
    target: str | None = None
    operation: str | None = None
    min: float | None = None
    max: float | None = None


class GoldStep(BaseModel):
    step: int
    tool: str
    args: dict[str, Any]
    observation: dict[str, Any]
    state: dict[str, Any]


class Task(BaseModel):
    id: str
    family: Family
    prompt: str
    expected_answer: float
    tolerance: float = 0.01
    gold_steps: list[GoldStep]
    constraints: list[Constraint]
    world: dict[str, Any]


class VerificationResult(BaseModel):
    passed: bool
    error_code: str | None = None
    details: str = ""


class InjectionRecord(BaseModel):
    inject_type: InjectionType
    inject_step: int | None
    fired: bool = False
    tool: str | None = None
    args: dict[str, Any] | None = None
    field: str | None = None
    original: Any = None
    injected: Any = None
    changes_answer: bool | None = None  # None: not fired, or logged before this field existed
    strategy: str | None = None
    reason: str | None = None


class TokenUsage(BaseModel):
    prompt: int = 0
    completion: int = 0
    estimated: bool = False

    @property
    def total(self) -> int:
        return self.prompt + self.completion


class TraceEvent(BaseModel):
    """One LLM turn. `prompt` holds the messages added since the previous turn;
    concatenating the `prompt` and `response` fields of all events rebuilds the full context."""

    turn: int
    timestamp: str
    prompt: list[dict[str, str]]
    response: str
    tokens: TokenUsage
    parsed_action: dict[str, Any] | None = None
    parse_error: str | None = None
    tool_call: dict[str, Any] | None = None
    tool_call_index: int | None = None
    observation: dict[str, Any] | None = None
    clean_observation: dict[str, Any] | None = None
    injected: bool = False
    verification: VerificationResult | None = None
    state_check: VerificationResult | None = None
    consistency_check: dict[str, Any] | None = None
    feedback: str | None = None


class RunRecord(BaseModel):
    run_id: str
    task_id: str
    family: Family
    seed: int
    model: str
    backend: str
    mode: Mode
    inject_step: int | None
    inject_type: InjectionType
    tasks_file: str
    tasks_sha256: str
    anchor_every: int | None = None
    started_at: str
    finished_at: str
    trace: list[TraceEvent]
    final_answer: float | None = None
    expected_answer: float
    correct: bool
    final_verification: VerificationResult
    injection: InjectionRecord
    detected_at: int | None = None
    corrected_at: int | None = None
    recovery_steps: int | None = None
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    n_tool_calls: int = 0
    n_turns: int = 0
    terminated: Literal["final_answer", "max_turns", "llm_error"] = "final_answer"


class MetricsRow(BaseModel):
    model: str
    mode: Mode
    inject_type: InjectionType
    inject_step: int | None
    n_runs: int
    n_fired: int
    n_effective: int
    clean_accuracy: float | None
    perturbed_accuracy: float | None
    error_survival_rate: float | None
    shared_survival_rate: float | None
    harmless_error_rate: float | None
    recovery_steps: float | None
    detection_rate: float | None
    false_alarm_rate: float | None
    tokens_per_correct_task: float | None


def load_tasks(path: str | Path) -> list[Task]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Task.model_validate_json(line) for line in lines if line.strip()]


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
