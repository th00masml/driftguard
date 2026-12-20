from __future__ import annotations

from pathlib import Path

import pytest

from driftguard.schemas import Task, load_tasks
from driftguard.verifiers import (
    StateVerifier,
    check_precedence,
    parse_number,
    verify_final_answer,
    verify_observation,
)

TASKS = {t.id: t for t in load_tasks(Path(__file__).resolve().parents[1] / "benchmarks" /
                                     "tasks.jsonl")}


def task(family: str) -> Task:
    return TASKS[f"{family}-01"]


def gold_obs(t: Task, step: int) -> dict:
    return dict(t.gold_steps[step - 1].observation)


# ----------------------------------------------------------------- final answer


@pytest.mark.parametrize("answer", [None, "n/a", float("nan"), True])
def test_final_answer_rejects_non_numbers(answer):
    result = verify_final_answer(task("budget"), answer)
    assert not result.passed and result.error_code == "NO_ANSWER"


def test_final_answer_tolerance_and_strings():
    t = task("pipeline")
    assert verify_final_answer(t, t.expected_answer + 0.009).passed
    assert verify_final_answer(t, f"{t.expected_answer:,.2f}").passed
    wrong = verify_final_answer(t, t.expected_answer + t.tolerance + 0.01)
    assert not wrong.passed and wrong.error_code == "WRONG_ANSWER"


def test_parse_number_units():
    assert parse_number("12,140.00 PLN") == 12140.0
    assert parse_number("40 days") == 40.0


# ----------------------------------------------------------------- observations


def test_schema_missing_field():
    t = task("budget")
    obs = gold_obs(t, 2)
    del obs["total_cost"]
    result = verify_observation(t, "get_phase", obs)
    assert result.error_code == "SCHEMA_MISSING_FIELD" and "total_cost" in result.details


def test_budget_invariants():
    t = task("budget")
    obs = gold_obs(t, 2)
    assert verify_observation(t, "get_phase", obs).passed
    shifted = {**obs, "total_cost": obs["total_cost"] * 1.15}
    assert verify_observation(t, "get_phase", shifted).error_code == "INVARIANT_VIOLATION"
    negated = {**obs, "approved": not obs["approved"]}
    assert verify_observation(t, "get_phase", negated).error_code == "INVARIANT_VIOLATION"
    bad_type = {**obs, "approved": "yes"}
    assert verify_observation(t, "get_phase", bad_type).error_code == "SCHEMA_TYPE"


def test_schedule_invariant():
    t = task("schedule")
    obs = gold_obs(t, 1)
    assert verify_observation(t, "get_task", obs).passed
    obs["resource_available"] = not obs["resource_available"]
    assert verify_observation(t, "get_task", obs).error_code == "INVARIANT_VIOLATION"


def test_pipeline_operand_range():
    t = task("pipeline")
    obs = {"step": 1, "label": "x", "operation": "multiply", "operand": 1.3, "enabled": True}
    result = verify_observation(t, "get_adjustment", obs)
    assert result.error_code == "CONSTRAINT_VIOLATION"
    obs["operand"] = 1.1
    assert verify_observation(t, "get_adjustment", obs).passed


def test_tool_error_is_rejected():
    assert verify_observation(task("budget"), "get_phase", {"error": "x"}).error_code == (
        "TOOL_ERROR")


# ----------------------------------------------------------------- precedence (z3)


def test_precedence_with_z3():
    t = task("pipeline")
    assert check_precedence(t, ["__init__", "step_1", "step_2"]).passed
    out_of_order = check_precedence(t, ["__init__", "step_2", "step_1"])
    assert out_of_order.error_code == "ORDER_VIOLATION"
    assert not check_precedence(t, ["step_1"]).passed  # prerequisite never visited


# ----------------------------------------------------------------- online verifier


def test_state_verifier_full_gold_path():
    t = task("schedule")
    v = StateVerifier(t)
    assert not v.check_final(t.expected_answer).passed  # nothing verified yet
    for step in t.gold_steps:
        assert v.check_observation(step.tool, step.args, step.observation).passed
        assert v.check_declared(step.state["value"]).passed
    assert v.check_final(t.expected_answer).passed
    mismatch = v.check_final(t.expected_answer + 3)
    assert mismatch.error_code == "FINAL_MISMATCH"


def test_state_verifier_does_not_commit_rejected_observation():
    t = task("budget")
    v = StateVerifier(t)
    first = t.gold_steps[0]
    v.check_observation(first.tool, first.args, first.observation)
    before = v.value
    step = t.gold_steps[1]
    corrupted = {**step.observation, "total_cost": step.observation["total_cost"] + 999}
    assert not v.check_observation(step.tool, step.args, corrupted).passed
    assert v.value == before
    assert v.check_observation(step.tool, step.args, step.observation).passed
    assert v.value == step.state["value"]
    assert v.check_declared(step.state["value"] + 10).error_code == "STATE_MISMATCH"


def test_state_verifier_order_violation():
    t = task("pipeline")
    v = StateVerifier(t)
    step2 = t.gold_steps[2]
    result = v.check_observation(step2.tool, step2.args, step2.observation)
    assert result.error_code == "ORDER_VIOLATION"


def test_state_constraint_catches_budget_overrun():
    t = task("budget")
    v = StateVerifier(t)
    first = t.gold_steps[0]
    v.check_observation(first.tool, first.args, {**first.observation, "budget": 1})
    # budget=1 passes the observation checks, but funding the first phase (always approved
    # by construction) drives the state below the min_value constraint.
    step = t.gold_steps[1]
    assert step.observation["approved"]
    result = v.check_observation(step.tool, step.args, step.observation)
    assert result.error_code == "CONSTRAINT_VIOLATION"
