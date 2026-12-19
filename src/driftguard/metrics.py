"""Error-propagation and cost metrics computed from RunRecords.

Definitions (per model x mode x inject_type x inject_step group):
- clean_accuracy: accuracy of the clean runs (inject_type == none) of the same model and mode.
- perturbed_accuracy: accuracy over perturbed runs whose injection actually fired.
- error_survival_rate: among fired runs, the share whose final answer is wrong. When a clean
  run of the same (model, mode, seed, task) exists, a fired run counts only if that clean run
  was correct, so failures the agent makes anyway are not blamed on the injection.
- recovery_steps: mean of (tool-call index of the first re-fetch of the perturbed item minus
  inject_step) over fired runs that re-fetched it. Reported for goal_anchoring and
  verified_state only.
- detection_rate: share of fired runs where the perturbation was flagged (verifier rejection
  or a consistency check reporting `consistent: false`).
- tokens_per_correct_task: (prompt + completion tokens of all runs in the group) / correct runs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from driftguard.schemas import InjectionType, MetricsRow, Mode, RunRecord


def load_records(path: str | Path) -> list[RunRecord]:
    path = Path(path)
    files = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
    records = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(RunRecord.model_validate_json(line))
    return records


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _clean_index(records: Iterable[RunRecord]) -> dict[tuple, bool]:
    index: dict[tuple, bool] = {}
    for r in records:
        if r.inject_type is InjectionType.NONE:
            index[(r.model, r.mode, r.seed, r.task_id)] = r.correct
    return index


def _row(key: tuple, runs: list[RunRecord], clean_acc: float | None, clean_idx) -> MetricsRow:
    model, mode, inject_type, inject_step = key
    correct = sum(r.correct for r in runs)
    total_tokens = sum(r.tokens.prompt + r.tokens.completion for r in runs)
    tokens_per_correct = total_tokens / correct if correct else None

    if inject_type is InjectionType.NONE:
        return MetricsRow(
            model=model, mode=mode, inject_type=inject_type, inject_step=None,
            n_runs=len(runs), n_fired=0, clean_accuracy=clean_acc, perturbed_accuracy=None,
            error_survival_rate=None, recovery_steps=None, detection_rate=None,
            tokens_per_correct_task=tokens_per_correct,
        )

    fired = [r for r in runs if r.injection.fired]
    survival_pool = [
        r for r in fired if clean_idx.get((r.model, r.mode, r.seed, r.task_id), True)
    ]
    survived = [r for r in survival_pool if not r.correct]
    recoveries = [float(r.recovery_steps) for r in fired if r.recovery_steps is not None]
    return MetricsRow(
        model=model,
        mode=mode,
        inject_type=inject_type,
        inject_step=inject_step,
        n_runs=len(runs),
        n_fired=len(fired),
        clean_accuracy=clean_acc,
        perturbed_accuracy=_mean([float(r.correct) for r in fired]),
        error_survival_rate=len(survived) / len(survival_pool) if survival_pool else None,
        recovery_steps=None if mode is Mode.BASELINE_REACT else _mean(recoveries),
        detection_rate=_mean([float(r.detected_at is not None) for r in fired]),
        tokens_per_correct_task=tokens_per_correct,
    )


def compute_metrics(records: list[RunRecord], *, by_step: bool = True) -> list[MetricsRow]:
    """One row per (model, mode, inject_type[, inject_step]). Clean rows come first."""
    clean_idx = _clean_index(records)
    clean_acc: dict[tuple, float] = {}
    clean_groups: dict[tuple, list[RunRecord]] = defaultdict(list)
    for r in records:
        if r.inject_type is InjectionType.NONE:
            clean_groups[(r.model, r.mode)].append(r)
    for k, runs in clean_groups.items():
        clean_acc[k] = sum(r.correct for r in runs) / len(runs)

    groups: dict[tuple, list[RunRecord]] = defaultdict(list)
    for r in records:
        step = r.inject_step if by_step else None
        groups[(r.model, r.mode, r.inject_type, step)].append(r)

    mode_order = {m: i for i, m in enumerate(Mode)}
    type_order = {t: i for i, t in enumerate(InjectionType)}
    rows = [
        _row(k, runs, clean_acc.get((k[0], k[1])), clean_idx) for k, runs in groups.items()
    ]
    rows.sort(key=lambda r: (r.model, mode_order[r.mode], type_order[r.inject_type],
                             r.inject_step or 0))
    return rows


def _fmt(value: float | None, pct: bool = False, digits: int = 2) -> str:
    if value is None:
        return "-"
    return f"{value:.0%}" if pct else f"{value:.{digits}f}"


def _step_label(r: MetricsRow) -> str:
    if r.inject_type is InjectionType.NONE:
        return "-"
    return str(r.inject_step) if r.inject_step is not None else "all"


def markdown_table(rows: list[MetricsRow]) -> str:
    header = (
        "| model | mode | inject_type | step | n | fired | clean_acc | perturbed_acc | "
        "survival | detection | recovery_steps | tokens/correct |"
    )
    sep = "|" + "---|" * 12
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r.model} | {r.mode.value} | {r.inject_type.value} | "
            f"{_step_label(r)} | {r.n_runs} | "
            f"{r.n_fired} | {_fmt(r.clean_accuracy, True)} | {_fmt(r.perturbed_accuracy, True)} | "
            f"{_fmt(r.error_survival_rate, True)} | {_fmt(r.detection_rate, True)} | "
            f"{_fmt(r.recovery_steps)} | {_fmt(r.tokens_per_correct_task, digits=0)} |"
        )
    return "\n".join(lines)
