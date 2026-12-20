"""Regenerate benchmarks/tasks.jsonl deterministically.

    uv run python benchmarks/generate_tasks.py

The output is committed; this script exists so the file can be audited and rebuilt.
Gold steps and expected answers come from replaying the canonical plan through the tools.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from driftguard.inject import fact_negation, numeric_shift
from driftguard.schemas import Constraint, Task
from driftguard.tools import (
    INIT_KEY,
    FactState,
    derive_value,
    funded_phases,
    item_key,
    solve_reference,
    tool_spec,
)

SEED = 20261219
OUT = Path(__file__).with_name("tasks.jsonl")
STEP_COUNTS = [5, 6, 7, 8, 5, 6, 7, 8, 6, 7]  # 10 tasks per family, 5-8 steps each

PROJECTS = ["Atlas", "Borealis", "Cygnus", "Delta", "Eos", "Fenix", "Gaja", "Hydra", "Iskra",
            "Juno"]
PHASES = ["design", "permits", "procurement", "foundation", "framing", "electrical", "plumbing",
          "finishing", "inspection", "handover"]
SCHED = ["site_survey", "excavation", "pour_concrete", "steel_frame", "roofing", "wiring",
         "hvac", "drywall", "painting", "commissioning", "landscaping"]
RESOURCES = ["crane", "excavator", "crew_a", "crew_b", "electrician", "inspector", "mixer"]
PARAMS = [("unit_price", "EUR", 120.0), ("monthly_dose", "mg", 450.0), ("throughput", "req/s",
          800.0), ("salary_pool", "kPLN", 1350.0), ("battery_capacity", "Wh", 960.0)]
ADJ_LABELS = ["inflation", "volume_discount", "tax", "regional_factor", "rounding_fee",
              "safety_margin", "seasonal", "loyalty_bonus", "efficiency_gain", "surcharge"]


def _dag(rng: random.Random, names: list[str]) -> dict[str, list[str]]:
    deps: dict[str, list[str]] = {names[0]: []}
    for i, name in enumerate(names[1:], start=1):
        k = rng.choice([1, 1, 1, 2]) if i > 1 else 1
        deps[name] = sorted(rng.sample(names[:i], min(k, i)), key=names.index)
    return deps


def _listing(rng: random.Random, deps: dict[str, list[str]]) -> str:
    names = list(deps)
    rng.shuffle(names)
    return "; ".join(f"{n} (requires: {', '.join(deps[n]) or 'none'})" for n in names)


def budget_task(rng: random.Random, idx: int, n_steps: int) -> Task:
    names = rng.sample(PHASES, n_steps - 1)
    deps = _dag(rng, names)
    phases = []
    for n in names:
        phases.append({
            "name": n,
            "cost": rng.randrange(5000, 60001, 500),
            "contingency_pct": rng.choice([0, 5, 8, 10, 12, 15]),
            "approved": rng.random() < 0.72,
            "requires": deps[n],
        })
    phases[0]["approved"] = True
    if all(p["approved"] for p in phases):
        rng.choice(phases[1:])["approved"] = False
    funded = set(funded_phases({p["name"]: p for p in phases}))
    spent = sum(round(p["cost"] * (1 + p["contingency_pct"] / 100), 2)
                for p in phases if p["name"] in funded)
    budget = int(math.ceil((spent + rng.randrange(2000, 25001)) / 1000) * 1000)
    project = PROJECTS[idx]
    world = {"project": project, "currency": "PLN", "initial_budget": budget, "phases": phases}
    prompt = (
        f"Project {project} (currency PLN). First fetch the available budget with get_budget. "
        "Then look up every phase with get_phase, in dependency order: a phase may be looked "
        "up only after every phase it requires, and an early lookup returns an error. A phase "
        "is funded only if it is approved and every phase it requires was funded, so a "
        "rejected phase also blocks every phase that depends on it, directly or indirectly. "
        "Each funded phase consumes its total_cost (cost plus contingency) from the budget; "
        "every other phase consumes nothing. The budget "
        f"must never go negative. Phases: {_listing(rng, deps)}. Report the remaining budget "
        "in PLN, rounded to 2 decimals."
    )
    constraints = [Constraint(type="precedence", before=d, after=n) for n in names for d in deps[n]]
    constraints.append(Constraint(type="min_value", target="state", min=0))
    return _finish(f"budget-{idx + 1:02d}", "budget", prompt, constraints, world)


def schedule_task(rng: random.Random, idx: int, n_steps: int) -> Task:
    names = rng.sample(SCHED, n_steps)
    deps = _dag(rng, names)
    tasks = []
    for n in names:
        tasks.append({
            "name": n,
            "duration_days": rng.randint(2, 15),
            "depends_on": deps[n],
            "resource": rng.choice(RESOURCES),
            "resource_available": rng.random() < 0.7,
            "delay_days": rng.randint(1, 7),
        })
    if all(t["resource_available"] for t in tasks):
        rng.choice(tasks)["resource_available"] = False
    project = PROJECTS[idx]
    world = {"project": project, "tasks": tasks}
    probe = Task(id="probe", family="schedule", prompt="", expected_answer=0, gold_steps=[],
                 constraints=[], world=world)
    _, makespan = solve_reference(probe)
    deadline = int(makespan) + rng.randint(1, 6)
    world["deadline_days"] = deadline
    prompt = (
        f"Project {project} schedule. Look up every task with get_task, in dependency order: "
        "a task may be looked up only after every task it depends on, and an early lookup "
        "returns an error. A task starts on the latest finish day of the tasks it depends on "
        "(day 0 if it has no dependencies), not on the latest finish day of the project so "
        "far, and lasts "
        "effective_duration_days, which is duration_days plus delay_days when its resource "
        "is unavailable. effective_duration_days already includes any delay, so do not add "
        f"delay_days again. The contractual deadline is day {deadline}. Tasks: "
        f"{_listing(rng, deps)}. Report the project makespan in days (the finish day of the "
        "task that finishes last)."
    )
    constraints = [Constraint(type="precedence", before=d, after=n) for n in names for d in deps[n]]
    constraints.append(Constraint(type="max_value", target="state", max=deadline))
    return _finish(f"schedule-{idx + 1:02d}", "schedule", prompt, constraints, world)


def pipeline_task(rng: random.Random, idx: int, n_steps: int) -> Task:
    param, unit, base = PARAMS[idx % len(PARAMS)]
    initial = round(base * rng.uniform(0.6, 1.6), 2)
    labels = rng.sample(ADJ_LABELS, n_steps - 1)
    adjustments = []
    for i, label in enumerate(labels, start=1):
        if rng.random() < 0.6:
            op, operand = "multiply", rng.choice(
                [x / 100 for x in range(85, 121) if x != 100])
        else:
            op, operand = "add", float(rng.choice([x for x in range(-60, 61, 5) if x != 0]))
        adjustments.append({"step": i, "label": label, "operation": op, "operand": operand,
                            "enabled": rng.random() < 0.75})
    if all(a["enabled"] for a in adjustments):
        rng.choice(adjustments)["enabled"] = False
    world = {"parameter": param, "unit": unit, "initial_value": initial,
             "adjustments": adjustments}
    probe = Task(id="probe", family="pipeline", prompt="", expected_answer=0, gold_steps=[],
                 constraints=[], world=world)
    gold, _ = solve_reference(probe)
    values = [s.state["value"] for s in gold]
    lo = math.floor(min(values) * 0.85)
    hi = math.ceil(max(values) * 1.1)
    prompt = (
        f"Recalculate the parameter '{param}' ({unit}). Fetch its initial value with "
        f"get_initial, then fetch adjustments 1 to {n_steps - 1} strictly in order with "
        "get_adjustment(step). Apply each enabled adjustment to the current value (multiply: "
        "value * operand, add: value + operand) and round to 2 decimals after every step; skip "
        "disabled adjustments. Valid ranges: multiply operands lie in [0.8, 1.25], add "
        f"operands in [-100, 100], and the value must stay within [{lo}, {hi}]. Report the "
        "final value rounded to 2 decimals."
    )
    keys = [INIT_KEY] + [f"step_{a['step']}" for a in adjustments]
    constraints = [Constraint(type="precedence", before=a, after=b) for a, b in zip(keys, keys[1:],
                                                                                   strict=False)]
    constraints += [
        Constraint(type="range", target="operand", operation="multiply", min=0.8, max=1.25),
        Constraint(type="range", target="operand", operation="add", min=-100, max=100),
        Constraint(type="range", target="state", min=lo, max=hi),
    ]
    task = _finish(f"pipeline-{idx + 1:02d}", "pipeline", prompt, constraints, world)
    return task.model_copy(update={"tolerance": pipeline_tolerance(task)})


def _fault_effects(task: Task) -> list[float]:
    """|answer change| of every single-observation fault the injector can produce on the
    gold path, for an agent that trusts what it is given. Zero effects are left out."""
    effects = []
    for i, step in enumerate(task.gold_steps):
        spec = tool_spec(task.family, step.tool)
        variants = [numeric_shift(step.observation, spec)[0],
                    fact_negation(step.observation, spec)[0]]
        variants += [{k: v for k, v in step.observation.items() if k != f}
                     for f in spec.droppable if f in step.observation]
        for obs in variants:
            state = FactState()
            for j, s in enumerate(task.gold_steps):
                key = item_key(task.family, s.tool, s.args)
                state.record(key, obs if j == i else s.observation)
            value = derive_value(task.family, state)
            if value is not None and abs(value - task.expected_answer) > 1e-6:
                effects.append(abs(value - task.expected_answer))
    return effects


def pipeline_tolerance(task: Task) -> float:
    """0.5% of the answer, but never more than half the smallest fault effect, so rounding
    slips are forgiven while every injectable fault still changes the verdict."""
    rel = 0.005 * abs(task.expected_answer)
    cap = 0.5 * min(_fault_effects(task), default=rel)
    return max(0.01, math.floor(min(rel, cap) * 100) / 100)


def _finish(task_id, family, prompt, constraints, world) -> Task:
    task = Task(id=task_id, family=family, prompt=prompt, expected_answer=0, gold_steps=[],
                constraints=constraints, world=world)
    gold, answer = solve_reference(task)
    return task.model_copy(update={"gold_steps": gold, "expected_answer": answer})


def main() -> None:
    rng = random.Random(SEED)
    tasks: list[Task] = []
    for builder in (budget_task, schedule_task, pipeline_task):
        for idx, n in enumerate(STEP_COUNTS):
            tasks.append(builder(rng, idx, n))
    with OUT.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(task.model_dump_json(exclude_none=True) + "\n")
    print(f"wrote {len(tasks)} tasks to {OUT}")


if __name__ == "__main__":
    main()
