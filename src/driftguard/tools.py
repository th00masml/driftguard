"""Deterministic simulated tools, per-family state transitions and the reference solver.

Every task belongs to one family. A family defines its tools (pure functions of the task's
`world`), the fields each observation must carry, and how a sequence of observations turns
into the running state value that the agent reports and the final answer is read from.

State is a fact store keyed by item (phase, task, adjustment step). Re-fetching an item
replaces its fact, so re-calling a tool after a corrupted observation repairs the state.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from driftguard.schemas import GoldStep, Task

INIT_KEY = "__init__"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    signature: str
    description: str
    required_fields: tuple[str, ...]
    numeric_fields: tuple[str, ...]
    bool_fields: tuple[str, ...]
    key_numeric: str | None
    key_bool: str | None
    droppable: tuple[str, ...]


TOOL_SPECS: dict[str, dict[str, ToolSpec]] = {
    "budget": {
        "get_budget": ToolSpec(
            name="get_budget",
            signature="get_budget()",
            description="Returns the project's total available budget.",
            required_fields=("project", "currency", "budget"),
            numeric_fields=("budget",),
            bool_fields=(),
            key_numeric="budget",
            key_bool=None,
            droppable=("budget",),
        ),
        "get_phase": ToolSpec(
            name="get_phase",
            signature='get_phase(name: str)',
            description=(
                "Returns a phase: cost, contingency_pct, total_cost (cost plus contingency), "
                "approved flag, status and the phases it requires."
            ),
            required_fields=(
                "phase", "cost", "contingency_pct", "total_cost", "approved", "status", "requires",
            ),
            numeric_fields=("cost", "contingency_pct", "total_cost"),
            bool_fields=("approved",),
            key_numeric="total_cost",
            key_bool="approved",
            droppable=("total_cost", "approved"),
        ),
    },
    "schedule": {
        "get_task": ToolSpec(
            name="get_task",
            signature="get_task(name: str)",
            description=(
                "Returns a task: duration_days, depends_on, resource, resource_available, "
                "delay_days (applied only when the resource is unavailable) and "
                "effective_duration_days."
            ),
            required_fields=(
                "task", "duration_days", "depends_on", "resource", "resource_available",
                "delay_days", "effective_duration_days",
            ),
            numeric_fields=("duration_days", "delay_days", "effective_duration_days"),
            bool_fields=("resource_available",),
            key_numeric="effective_duration_days",
            key_bool="resource_available",
            droppable=("effective_duration_days", "depends_on"),
        ),
    },
    "pipeline": {
        "get_initial": ToolSpec(
            name="get_initial",
            signature="get_initial()",
            description="Returns the parameter's initial value and unit.",
            required_fields=("parameter", "unit", "value"),
            numeric_fields=("value",),
            bool_fields=(),
            key_numeric="value",
            key_bool=None,
            droppable=("value",),
        ),
        "get_adjustment": ToolSpec(
            name="get_adjustment",
            signature="get_adjustment(step: int)",
            description=(
                "Returns adjustment number `step`: label, operation (multiply|add), operand and "
                "whether it is enabled."
            ),
            required_fields=("step", "label", "operation", "operand", "enabled"),
            numeric_fields=("operand",),
            bool_fields=("enabled",),
            key_numeric="operand",
            key_bool="enabled",
            droppable=("operand", "enabled"),
        ),
    },
}

VALUE_MEANING = {
    "budget": (
        "the remaining budget after paying for every funded phase seen so far (a phase is "
        "funded when it is approved and every phase it requires was funded)"
    ),
    "schedule": "the latest finish day among the tasks seen so far (the makespan so far)",
    "pipeline": "the parameter value after applying every adjustment seen so far",
}


class ToolError(Exception):
    pass


def tool_spec(family: str, tool: str) -> ToolSpec:
    try:
        return TOOL_SPECS[family][tool]
    except KeyError as exc:
        valid = ", ".join(sorted(TOOL_SPECS[family]))
        raise ToolError(
            f"unknown tool {tool!r} for family {family!r}; valid tools: {valid}"
        ) from exc


def _find(items: list[dict[str, Any]], key: str, value: Any) -> dict[str, Any]:
    for item in items:
        if item[key] == value:
            return item
    raise ToolError(f"no item with {key}={value!r}")


def _budget_tool(world: dict[str, Any], tool: str, args: dict[str, Any]) -> dict[str, Any]:
    if tool == "get_budget":
        return {
            "project": world["project"],
            "currency": world["currency"],
            "budget": world["initial_budget"],
        }
    phase = _find(world["phases"], "name", args.get("name"))
    total = round(phase["cost"] * (1 + phase["contingency_pct"] / 100), 2)
    return {
        "phase": phase["name"],
        "cost": phase["cost"],
        "contingency_pct": phase["contingency_pct"],
        "total_cost": total,
        "approved": phase["approved"],
        "status": "approved" if phase["approved"] else "rejected",
        "requires": list(phase["requires"]),
    }


def _schedule_tool(world: dict[str, Any], tool: str, args: dict[str, Any]) -> dict[str, Any]:
    task = _find(world["tasks"], "name", args.get("name"))
    delay = 0 if task["resource_available"] else task["delay_days"]
    return {
        "task": task["name"],
        "duration_days": task["duration_days"],
        "depends_on": list(task["depends_on"]),
        "resource": task["resource"],
        "resource_available": task["resource_available"],
        "delay_days": task["delay_days"],
        "effective_duration_days": task["duration_days"] + delay,
    }


def _pipeline_tool(world: dict[str, Any], tool: str, args: dict[str, Any]) -> dict[str, Any]:
    if tool == "get_initial":
        return {
            "parameter": world["parameter"],
            "unit": world["unit"],
            "value": world["initial_value"],
        }
    try:
        step = int(args.get("step"))
    except (TypeError, ValueError) as exc:
        raise ToolError(f"step must be an integer, got {args.get('step')!r}") from exc
    adj = _find(world["adjustments"], "step", step)
    return copy.deepcopy(adj)


_FAMILY_TOOLS = {"budget": _budget_tool, "schedule": _schedule_tool, "pipeline": _pipeline_tool}


ORDER_ENFORCED = ("budget", "schedule")


def missing_prerequisites(task: Task, key: str, done: set[str]) -> list[str]:
    """Prerequisites of item `key` (precedence constraints) not yet looked up."""
    return [
        c.before for c in task.constraints
        if c.type == "precedence" and c.after == key and c.before not in done
    ]


def execute_tool(
    task: Task, tool: str, args: dict[str, Any] | None, done: set[str] | None = None
) -> dict[str, Any]:
    """Run a simulated tool. Errors come back as `{"error": ...}` observations, never raise.

    With `done` (item keys already looked up successfully), budget and schedule lookups that
    come before their prerequisites are refused, so an agent cannot read ahead of the order
    the task prescribes."""
    args = args or {}
    try:
        tool_spec(task.family, tool)
        obs = _FAMILY_TOOLS[task.family](task.world, tool, args)
    except (ToolError, KeyError) as exc:
        return {"error": str(exc)}
    if done is not None and task.family in ORDER_ENFORCED:
        key = item_key(task.family, tool, args)
        missing = missing_prerequisites(task, key, done)
        if missing:
            return {"error": f"look up {', '.join(missing)} first: {key} requires it"}
    return obs


def item_key(family: str, tool: str, args: dict[str, Any] | None) -> str:
    """Identity of the item a call looks up; used for state, precedence and corrections."""
    args = args or {}
    if tool in ("get_budget", "get_initial"):
        return INIT_KEY
    if tool == "get_adjustment":
        try:
            return f"step_{int(args.get('step'))}"
        except (TypeError, ValueError):
            return f"step_{args.get('step')}"
    return str(args.get("name"))


@dataclass
class FactState:
    """Facts gathered from observations, in first-seen order."""

    facts: dict[str, dict[str, Any]] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)

    def record(self, key: str, observation: dict[str, Any]) -> None:
        if key not in self.facts:
            self.order.append(key)
        self.facts[key] = observation

    def copy(self) -> FactState:
        return FactState(copy.deepcopy(self.facts), list(self.order))


def _num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, int | float):
        return float(value)
    return default


def _flag(value: Any, default: bool = True) -> bool:
    return value if isinstance(value, bool) else default


def funded_phases(facts: dict[str, dict[str, Any]]) -> list[str]:
    """Phases that get paid for: approved, and every required phase funded. A required phase
    that was never seen counts as unfunded."""
    memo: dict[str, bool] = {}

    def funded(key: str, stack: frozenset[str] = frozenset()) -> bool:
        if key not in memo:
            f = facts.get(key)
            if f is None or "error" in f or key in stack:
                return False
            reqs = f.get("requires") or []
            memo[key] = _flag(f.get("approved")) and all(
                funded(str(r), stack | {key}) for r in reqs
            )
        return memo[key]

    return [k for k in facts if k != INIT_KEY and "error" not in facts[k] and funded(k)]


def derive_value(family: str, state: FactState) -> float | None:
    """Running value implied by the facts. Missing fields fall back to neutral defaults
    (cost 0, flag True), i.e. the behaviour of an agent that trusts whatever it was given."""
    if family == "budget":
        init = state.facts.get(INIT_KEY)
        if init is None or not isinstance(init.get("budget"), int | float):
            return None
        funded = funded_phases(state.facts)
        spent = sum(_num(state.facts[k].get("total_cost")) for k in funded)
        return round(_num(init["budget"]) - spent, 2)

    if family == "schedule":
        # Finish days follow depends_on, not lookup order; an unseen dependency counts as 0.
        finish: dict[str, float] = {}

        def finish_day(key: str, stack: frozenset[str] = frozenset()) -> float:
            f = state.facts.get(key)
            if f is None or "error" in f or key in stack:
                return 0.0
            if key not in finish:
                deps = f.get("depends_on") or []
                start = max((finish_day(str(d), stack | {key}) for d in deps), default=0.0)
                duration = f.get("effective_duration_days", f.get("duration_days", 0))
                finish[key] = start + _num(duration)
            return finish[key]

        days = [finish_day(k) for k in state.order if "error" not in state.facts[k]]
        return round(max(days), 2) if days else None

    if family == "pipeline":
        init = state.facts.get(INIT_KEY)
        if init is None or not isinstance(init.get("value"), int | float):
            return None
        value = _num(init["value"])
        steps = sorted(
            (k for k in state.facts if k != INIT_KEY),
            key=lambda k: int(k.split("_")[1]) if k.split("_")[1].isdigit() else 10**6,
        )
        for key in steps:
            f = state.facts[key]
            if not _flag(f.get("enabled")) or not isinstance(f.get("operand"), int | float):
                continue
            if f.get("operation") == "multiply":
                value = round(value * f["operand"], 2)
            elif f.get("operation") == "add":
                value = round(value + f["operand"], 2)
        return round(value, 2)

    raise ValueError(f"unknown family {family!r}")


def plan_calls(task: Task) -> list[tuple[str, dict[str, Any]]]:
    """Canonical (gold) sequence of tool calls for a task."""
    w = task.world
    if task.family == "budget":
        return [("get_budget", {})] + [("get_phase", {"name": p["name"]}) for p in w["phases"]]
    if task.family == "schedule":
        return [("get_task", {"name": t["name"]}) for t in w["tasks"]]
    if task.family == "pipeline":
        return [("get_initial", {})] + [
            ("get_adjustment", {"step": a["step"]}) for a in w["adjustments"]
        ]
    raise ValueError(f"unknown family {task.family!r}")


def solve_reference(task: Task) -> tuple[list[GoldStep], float]:
    """Replay the canonical plan through the tools and return gold steps and the answer."""
    state = FactState()
    steps: list[GoldStep] = []
    for i, (tool, args) in enumerate(plan_calls(task), start=1):
        obs = execute_tool(task, tool, args, set(state.facts))
        if "error" in obs:
            raise ToolError(f"{task.id}: gold call {tool}({args}) failed: {obs['error']}")
        state.record(item_key(task.family, tool, args), obs)
        steps.append(
            GoldStep(
                step=i, tool=tool, args=args, observation=obs,
                state={"value": derive_value(task.family, state)},
            )
        )
    answer = derive_value(task.family, state)
    if answer is None:
        raise ToolError(f"{task.id}: reference solver produced no answer")
    return steps, answer


def describe_tools(family: str) -> str:
    return "\n".join(
        f"- {spec.signature}: {spec.description}" for spec in TOOL_SPECS[family].values()
    )
