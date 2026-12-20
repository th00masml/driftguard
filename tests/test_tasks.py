"""Every benchmark task is solvable and verifiable without any LLM."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from driftguard.schemas import Task, load_tasks
from driftguard.tools import execute_tool, plan_calls, solve_reference
from driftguard.verifiers import precedence_feasible, verify_final_answer, verify_gold_path

TASKS_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "tasks.jsonl"
TASKS = load_tasks(TASKS_PATH)


def test_suite_shape():
    assert len(TASKS) == 30
    assert len({t.id for t in TASKS}) == 30
    assert Counter(t.family for t in TASKS) == {"budget": 10, "schedule": 10, "pipeline": 10}


def closed_form(task: Task) -> float:
    """Independent answer computed straight from the world, bypassing tools and state code."""
    w = task.world
    if task.family == "budget":
        funded: set[str] = set()
        for p in w["phases"]:  # world order is a topological order of `requires`
            if p["approved"] and all(r in funded for r in p["requires"]):
                funded.add(p["name"])
        spent = sum(round(p["cost"] * (1 + p["contingency_pct"] / 100), 2)
                    for p in w["phases"] if p["name"] in funded)
        return round(w["initial_budget"] - spent, 2)
    if task.family == "schedule":
        finish: dict[str, int] = {}
        pending = list(w["tasks"])
        while pending:
            for t in pending:
                if all(d in finish for d in t["depends_on"]):
                    delay = 0 if t["resource_available"] else t["delay_days"]
                    start = max((finish[d] for d in t["depends_on"]), default=0)
                    finish[t["name"]] = start + t["duration_days"] + delay
                    pending.remove(t)
                    break
        return float(max(finish.values()))
    value = w["initial_value"]
    for a in sorted(w["adjustments"], key=lambda a: a["step"]):
        if a["enabled"]:
            value = round(value * a["operand"] if a["operation"] == "multiply"
                          else value + a["operand"], 2)
    return value


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_task_is_deterministically_solvable(task: Task):
    for key in ("id", "prompt", "expected_answer", "gold_steps", "constraints"):
        assert getattr(task, key) not in (None, "", [])
    assert 5 <= len(task.gold_steps) <= 8

    # The gold path replays exactly through the tools.
    calls = plan_calls(task)
    assert [(s.tool, s.args) for s in task.gold_steps] == calls
    for step in task.gold_steps:
        assert execute_tool(task, step.tool, step.args) == step.observation

    # Reference solver, closed form and stored answer agree.
    gold, answer = solve_reference(task)
    assert [g.state for g in gold] == [g.state for g in task.gold_steps]
    assert answer == pytest.approx(task.expected_answer, abs=1e-9)
    assert closed_form(task) == pytest.approx(task.expected_answer, abs=0.005)

    # Hard verifiers accept the gold path; z3 finds an order satisfying all precedences.
    assert verify_gold_path(task).passed, verify_gold_path(task).details
    assert verify_final_answer(task, task.expected_answer).passed
    sat, order = precedence_feasible(task)
    assert sat and len(order) == len(task.gold_steps)


def test_tasks_file_is_reproducible(tmp_path, monkeypatch):
    """Regenerating the suite gives a byte-identical file."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "generate_tasks", TASKS_PATH.with_name("generate_tasks.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "tasks.jsonl"
    monkeypatch.setattr(module, "OUT", out)
    module.main()
    assert out.read_bytes() == TASKS_PATH.read_bytes()


def test_file_sha256_ignores_crlf(tmp_path):
    from driftguard.schemas import file_sha256

    lf, crlf = tmp_path / "lf.jsonl", tmp_path / "crlf.jsonl"
    lf.write_bytes(b'{"a": 1}\n{"b": 2}\n')
    crlf.write_bytes(b'{"a": 1}\r\n{"b": 2}\r\n')
    assert file_sha256(lf) == file_sha256(crlf)


def test_budget_gating_changes_some_answers():
    """At least one task has an approved phase that a rejected prerequisite leaves unfunded."""
    gated = 0
    for task in TASKS:
        if task.family != "budget":
            continue
        approved = {p["name"] for p in task.world["phases"] if p["approved"]}
        names = [p["name"] for p in task.world["phases"]]
        assert names == sorted(names, key=names.index)
        gated += any(p["approved"] and not set(p["requires"]) <= approved
                     for p in task.world["phases"])
    assert gated >= 1


@pytest.mark.parametrize("task", [t for t in TASKS if t.family == "pipeline"], ids=lambda t: t.id)
def test_pipeline_tolerance_never_hides_a_fault(task: Task):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "generate_tasks", TASKS_PATH.with_name("generate_tasks.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert 0.01 <= task.tolerance <= 0.005 * abs(task.expected_answer) + 1e-9
    assert all(e > task.tolerance for e in module._fault_effects(task))
