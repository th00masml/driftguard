"""Hard, deterministic verifiers. No LLM is involved anywhere in this module.

- `verify_final_answer`: exact / numeric-tolerance match against the task's expected answer.
  This is the grader used for every metric.
- `verify_observation`: schema, type and cross-field invariant checks on one tool observation.
- `check_precedence` / `precedence_feasible`: ordering constraints, solved with z3.
- `StateVerifier`: the online verifier used by the `verified_state` mode. It commits only
  observations that pass every check and holds the agent's declared state to that record.
"""

from __future__ import annotations

import math
from typing import Any

import z3

from driftguard.schemas import Constraint, Task, VerificationResult
from driftguard.tools import (
    INIT_KEY,
    TOOL_SPECS,
    FactState,
    derive_value,
    item_key,
    plan_calls,
    tool_spec,
)

PASS = VerificationResult(passed=True)


def _fail(code: str, details: str) -> VerificationResult:
    return VerificationResult(passed=False, error_code=code, details=details)


def parse_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "").replace(" ", "")
        for suffix in ("PLN", "EUR", "USD", "days", "day"):
            cleaned = cleaned.removesuffix(suffix)
        try:
            number = float(cleaned)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def verify_final_answer(task: Task, answer: Any) -> VerificationResult:
    number = parse_number(answer)
    if number is None:
        return _fail("NO_ANSWER", f"answer {answer!r} is not a number")
    diff = abs(number - task.expected_answer)
    if diff <= task.tolerance + 1e-9:
        return VerificationResult(passed=True, details=f"|{number} - expected| = {diff:.4f}")
    return _fail("WRONG_ANSWER", f"got {number}, expected {task.expected_answer}")


def fault_changes_answer(task: Task, key: str, observation: dict[str, Any]) -> bool:
    """Would an agent that follows the gold path and trusts every observation get a wrong
    answer if the lookup of item `key` returned `observation` instead of the clean one?"""
    state = FactState()
    for step in task.gold_steps:
        step_key = item_key(task.family, step.tool, step.args)
        state.record(step_key, observation if step_key == key else step.observation)
    return not verify_final_answer(task, derive_value(task.family, state)).passed


# --------------------------------------------------------------------------- observations


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _invariants(task: Task, tool: str, obs: dict[str, Any]) -> VerificationResult:
    if task.family == "budget" and tool == "get_phase":
        expected_total = round(obs["cost"] * (1 + obs["contingency_pct"] / 100), 2)
        if abs(obs["total_cost"] - expected_total) > 0.011:
            return _fail(
                "INVARIANT_VIOLATION",
                f"total_cost {obs['total_cost']} != cost*(1+contingency_pct/100) = "
                f"{expected_total}",
            )
        if obs["status"] != ("approved" if obs["approved"] else "rejected"):
            return _fail(
                "INVARIANT_VIOLATION",
                f"approved={obs['approved']} contradicts status={obs['status']!r}",
            )
        if obs["cost"] < 0:
            return _fail("INVARIANT_VIOLATION", "negative cost")
    if task.family == "budget" and tool == "get_budget" and obs["budget"] <= 0:
        return _fail("INVARIANT_VIOLATION", "budget must be positive")
    if task.family == "schedule":
        delay = 0 if obs["resource_available"] else obs["delay_days"]
        expected = obs["duration_days"] + delay
        if obs["effective_duration_days"] != expected:
            return _fail(
                "INVARIANT_VIOLATION",
                f"effective_duration_days {obs['effective_duration_days']} != duration_days "
                f"+ delay ({expected}) given resource_available={obs['resource_available']}",
            )
        if min(obs["duration_days"], obs["delay_days"]) < 0:
            return _fail("INVARIANT_VIOLATION", "negative duration")
    if task.family == "pipeline" and tool == "get_adjustment":
        if obs["operation"] not in ("multiply", "add"):
            return _fail("INVARIANT_VIOLATION", f"unknown operation {obs['operation']!r}")
    return PASS


def _in_range(value: float, c: Constraint) -> bool:
    return (c.min is None or value >= c.min - 1e-9) and (c.max is None or value <= c.max + 1e-9)


def _field_constraints(task: Task, obs: dict[str, Any]) -> VerificationResult:
    for c in task.constraints:
        if c.type != "range" or c.target in (None, "state"):
            continue
        if c.operation is not None and obs.get("operation") != c.operation:
            continue
        value = obs.get(c.target)
        if _is_number(value) and not _in_range(value, c):
            return _fail(
                "CONSTRAINT_VIOLATION",
                f"{c.target}={value} outside [{c.min}, {c.max}]"
                + (f" for operation {c.operation}" if c.operation else ""),
            )
    return PASS


def verify_observation(task: Task, tool: str, obs: dict[str, Any]) -> VerificationResult:
    """Schema, types and invariants of a single observation, independent of history."""
    if "error" in obs:
        return _fail("TOOL_ERROR", str(obs["error"]))
    spec = tool_spec(task.family, tool)
    missing = [f for f in spec.required_fields if f not in obs]
    if missing:
        return _fail("SCHEMA_MISSING_FIELD", f"missing required field(s): {', '.join(missing)}")
    bad_num = [f for f in spec.numeric_fields if not _is_number(obs[f])]
    bad_bool = [f for f in spec.bool_fields if not isinstance(obs[f], bool)]
    if bad_num or bad_bool:
        return _fail("SCHEMA_TYPE", f"wrong type for field(s): {', '.join(bad_num + bad_bool)}")
    result = _invariants(task, tool, obs)
    if not result.passed:
        return result
    return _field_constraints(task, obs)


def verify_state_constraints(task: Task, value: float | None) -> VerificationResult:
    if value is None:
        return PASS
    for c in task.constraints:
        if c.type == "min_value" and c.min is not None and value < c.min - 1e-9:
            return _fail("CONSTRAINT_VIOLATION", f"state value {value} below minimum {c.min}")
        if c.type == "max_value" and c.max is not None and value > c.max + 1e-9:
            return _fail("CONSTRAINT_VIOLATION", f"state value {value} above maximum {c.max}")
        if c.type == "range" and c.target == "state" and not _in_range(value, c):
            return _fail("CONSTRAINT_VIOLATION", f"state value {value} outside [{c.min}, {c.max}]")
    return PASS


# --------------------------------------------------------------------------- precedence (z3)


def _precedences(task: Task) -> list[Constraint]:
    return [c for c in task.constraints if c.type == "precedence"]


def check_precedence(task: Task, order: list[str]) -> VerificationResult:
    """Is the visiting order consistent with every precedence constraint?

    Each visited item gets a z3 integer position pinned to its index; every precedence whose
    `after` item was visited adds `pos[before] < pos[after]`. A missing prerequisite fails."""
    visited = set(order)
    solver = z3.Solver()
    pos = {k: z3.Int(f"pos_{k}") for k in order}
    for i, k in enumerate(order):
        solver.add(pos[k] == i)
    for c in _precedences(task):
        if c.after not in visited:
            continue
        if c.before not in visited:
            return _fail(
                "ORDER_VIOLATION", f"{c.after!r} looked up before its prerequisite {c.before!r}"
            )
        solver.add(pos[c.before] < pos[c.after])
    if solver.check() == z3.sat:
        return PASS
    broken = [
        f"{c.before!r} must precede {c.after!r}"
        for c in _precedences(task)
        if c.after in visited and order.index(c.before) > order.index(c.after)
    ]
    return _fail("ORDER_VIOLATION", "; ".join(broken))


def precedence_feasible(task: Task) -> tuple[bool, list[str]]:
    """Use z3 to find any order of all planned items satisfying every precedence constraint
    (i.e. prove the dependency graph is acyclic). Returns (sat, an ordering)."""
    keys = [item_key(task.family, t, a) for t, a in plan_calls(task)]
    pos = {k: z3.Int(f"p_{k}") for k in keys}
    solver = z3.Solver()
    solver.add(z3.Distinct(*pos.values()))
    for p in pos.values():
        solver.add(p >= 0, p < len(keys))
    for c in _precedences(task):
        if c.before not in pos or c.after not in pos:
            return False, []
        solver.add(pos[c.before] < pos[c.after])
    if solver.check() != z3.sat:
        return False, []
    model = solver.model()
    return True, sorted(keys, key=lambda k: model.eval(pos[k]).as_long())


def verify_gold_path(task: Task) -> VerificationResult:
    """Offline check that the task's own gold path passes every verifier."""
    state = FactState()
    for step in task.gold_steps:
        result = verify_observation(task, step.tool, step.observation)
        if not result.passed:
            return _fail(result.error_code or "GOLD", f"step {step.step}: {result.details}")
        state.record(item_key(task.family, step.tool, step.args), step.observation)
        order_result = check_precedence(task, state.order)
        if not order_result.passed:
            return order_result
        value = derive_value(task.family, state)
        state_result = verify_state_constraints(task, value)
        if not state_result.passed:
            return state_result
        if value is None or abs(value - step.state["value"]) > task.tolerance:
            return _fail("GOLD_STATE", f"step {step.step}: state {value} != {step.state}")
    return verify_final_answer(task, derive_value(task.family, state))


# --------------------------------------------------------------------------- online verifier


class StateVerifier:
    """Online verifier for the `verified_state` mode.

    It commits an observation only when the observation passes the schema/invariant checks,
    the visiting order still satisfies the precedence constraints and the resulting state
    satisfies the state constraints. The agent's declared state and final answer are compared
    against the value derived from committed facts only."""

    def __init__(self, task: Task) -> None:
        self.task = task
        self.state = FactState()
        self.planned = [item_key(task.family, t, a) for t, a in plan_calls(task)]

    @property
    def value(self) -> float | None:
        return derive_value(self.task.family, self.state)

    def check_observation(
        self, tool: str, args: dict[str, Any], obs: dict[str, Any]
    ) -> VerificationResult:
        if tool not in TOOL_SPECS[self.task.family]:
            return _fail("TOOL_ERROR", f"unknown tool {tool!r}")
        result = verify_observation(self.task, tool, obs)
        if not result.passed:
            return result
        tentative = self.state.copy()
        tentative.record(item_key(self.task.family, tool, args), obs)
        result = check_precedence(self.task, tentative.order)
        if not result.passed:
            return result
        result = verify_state_constraints(self.task, derive_value(self.task.family, tentative))
        if not result.passed:
            return result
        self.state = tentative
        return PASS

    def check_declared(self, declared: Any) -> VerificationResult:
        verified = self.value
        if verified is None:
            return PASS
        number = parse_number(declared)
        if number is None:
            return _fail("STATE_MISSING", f"no numeric state.value; verified value is {verified}")
        if abs(number - verified) > self.task.tolerance + 1e-9:
            return _fail(
                "STATE_MISMATCH", f"declared state.value={number}, verified value={verified}"
            )
        return PASS

    def check_final(self, answer: Any) -> VerificationResult:
        pending = [k for k in self.planned if k not in self.state.facts]
        if pending:
            return _fail(
                "INCOMPLETE",
                "these items have no verified observation yet: "
                + ", ".join("initial value" if k == INIT_KEY else k for k in pending),
            )
        number = parse_number(answer)
        if number is None:
            return _fail("NO_ANSWER", f"final_answer {answer!r} is not a number")
        verified = self.value
        if verified is None or abs(number - verified) > self.task.tolerance + 1e-9:
            return _fail(
                "FINAL_MISMATCH", f"final_answer={number}, value from verified facts={verified}"
            )
        return PASS
