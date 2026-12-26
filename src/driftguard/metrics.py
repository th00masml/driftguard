"""Error-propagation and cost metrics computed from RunRecords.

Definitions (per model x mode x inject_type x inject_step group):
- clean_accuracy: accuracy of the clean runs (inject_type == none) of the same model and mode.
- perturbed_accuracy: accuracy over perturbed runs whose injection actually fired.
- n_effective: fired runs whose fault can change the answer (`injection.changes_answer`), i.e.
  an agent on the gold path that trusts every observation would get it wrong.
- error_survival_rate: among effective runs, the share whose final answer is wrong. When a
  clean run of the same (model, mode, seed, task) exists, a run counts only if that clean run
  was correct, so failures the agent makes anyway are not blamed on the injection.
- shared_survival_rate: the same share, over only the (seed, task) pairs that every mode of the
  model solved in its clean run. Every mode is scored on the same tasks, so compare modes here.
- harmless_error_rate: share of wrong answers among the remaining fired runs (faults that
  cannot change the answer), with the same clean-run pairing as error_survival_rate.
- recovery_steps: mean of (tool-call index of the first re-fetch of the perturbed item minus
  inject_step) over fired runs that re-fetched it. Reported for goal_anchoring and
  verified_state only.
- detection_rate: share of fired runs where the perturbation was flagged (verifier rejection
  or a consistency check reporting `consistent: false`).
- false_alarm_rate: share of clean runs of the same model and mode with at least one such flag.
  Not defined for baseline_react, which has no checks.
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


def _shared_solved(records: list[RunRecord], clean_idx: dict[tuple, bool]) -> set[tuple]:
    """(model, seed, task) keys whose clean run is correct in every mode the model was run in."""
    modes: dict[str, set[Mode]] = defaultdict(set)
    for r in records:
        modes[r.model].add(r.mode)
    return {
        (model, seed, task_id)
        for model, seed, task_id in {(r.model, r.seed, r.task_id) for r in records}
        if all(clean_idx.get((model, m, seed, task_id), False) for m in modes[model])
    }


def _raised_alarm(r: RunRecord) -> bool:
    """Did a consistency check or the verifier flag an observation? Tool errors do not count:
    they are the agent's bad call, and faults are never injected into them."""
    for e in r.trace:
        if e.consistency_check and e.consistency_check.get("consistent") is False:
            return True
        if (
            e.tool_call is not None and e.verification is not None
            and not e.verification.passed and e.verification.error_code != "TOOL_ERROR"
        ):
            return True
    return False


def _error_rate(runs: list[RunRecord]) -> float | None:
    return _mean([float(not r.correct) for r in runs])


def _row(
    key: tuple, runs: list[RunRecord], clean_acc: float | None, false_alarms: float | None,
    clean_idx: dict[tuple, bool], shared: set[tuple],
) -> MetricsRow:
    model, mode, inject_type, inject_step = key
    correct = sum(r.correct for r in runs)
    total_tokens = sum(r.tokens.prompt + r.tokens.completion for r in runs)
    tokens_per_correct = total_tokens / correct if correct else None

    if inject_type is InjectionType.NONE:
        return MetricsRow(
            model=model, mode=mode, inject_type=inject_type, inject_step=None,
            n_runs=len(runs), n_fired=0, n_effective=0, clean_accuracy=clean_acc,
            perturbed_accuracy=None, error_survival_rate=None, shared_survival_rate=None,
            harmless_error_rate=None, recovery_steps=None, detection_rate=None,
            false_alarm_rate=false_alarms, tokens_per_correct_task=tokens_per_correct,
        )

    fired = [r for r in runs if r.injection.fired]
    # Records logged before `changes_answer` existed (None) stay in the effective pool.
    effective = [r for r in fired if r.injection.changes_answer is not False]
    harmless = [r for r in fired if r.injection.changes_answer is False]

    def paired(pool: list[RunRecord]) -> list[RunRecord]:
        return [r for r in pool if clean_idx.get((r.model, r.mode, r.seed, r.task_id), True)]

    recoveries = [float(r.recovery_steps) for r in fired if r.recovery_steps is not None]
    return MetricsRow(
        model=model,
        mode=mode,
        inject_type=inject_type,
        inject_step=inject_step,
        n_runs=len(runs),
        n_fired=len(fired),
        n_effective=len(effective),
        clean_accuracy=clean_acc,
        perturbed_accuracy=_mean([float(r.correct) for r in fired]),
        error_survival_rate=_error_rate(paired(effective)),
        shared_survival_rate=_error_rate(
            [r for r in effective if (r.model, r.seed, r.task_id) in shared]
        ),
        harmless_error_rate=_error_rate(paired(harmless)),
        recovery_steps=None if mode is Mode.BASELINE_REACT else _mean(recoveries),
        detection_rate=_mean([float(r.detected_at is not None) for r in fired]),
        false_alarm_rate=false_alarms,
        tokens_per_correct_task=tokens_per_correct,
    )


def compute_metrics(records: list[RunRecord], *, by_step: bool = True) -> list[MetricsRow]:
    """One row per (model, mode, inject_type[, inject_step]). Clean rows come first."""
    clean_idx = _clean_index(records)
    shared = _shared_solved(records, clean_idx)
    clean_acc: dict[tuple, float] = {}
    false_alarms: dict[tuple, float] = {}
    clean_groups: dict[tuple, list[RunRecord]] = defaultdict(list)
    for r in records:
        if r.inject_type is InjectionType.NONE:
            clean_groups[(r.model, r.mode)].append(r)
    for k, runs in clean_groups.items():
        clean_acc[k] = sum(r.correct for r in runs) / len(runs)
        if k[1] is not Mode.BASELINE_REACT:
            false_alarms[k] = sum(_raised_alarm(r) for r in runs) / len(runs)

    groups: dict[tuple, list[RunRecord]] = defaultdict(list)
    for r in records:
        step = r.inject_step if by_step else None
        groups[(r.model, r.mode, r.inject_type, step)].append(r)

    mode_order = {m: i for i, m in enumerate(Mode)}
    type_order = {t: i for i, t in enumerate(InjectionType)}
    rows = [
        _row(k, runs, clean_acc.get(k[:2]), false_alarms.get(k[:2]), clean_idx, shared)
        for k, runs in groups.items()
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
        "| model | mode | inject_type | step | n | fired | effective | clean_acc | "
        "perturbed_acc | survival | survival_shared | harmless_err | detection | false_alarm | "
        "recovery_steps | tokens/correct |"
    )
    sep = "|" + "---|" * 16
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r.model} | {r.mode.value} | {r.inject_type.value} | "
            f"{_step_label(r)} | {r.n_runs} | "
            f"{r.n_fired} | {r.n_effective} | {_fmt(r.clean_accuracy, True)} | "
            f"{_fmt(r.perturbed_accuracy, True)} | {_fmt(r.error_survival_rate, True)} | "
            f"{_fmt(r.shared_survival_rate, True)} | {_fmt(r.harmless_error_rate, True)} | "
            f"{_fmt(r.detection_rate, True)} | {_fmt(r.false_alarm_rate, True)} | "
            f"{_fmt(r.recovery_steps)} | {_fmt(r.tokens_per_correct_task, digits=0)} |"
        )
    return "\n".join(lines)
