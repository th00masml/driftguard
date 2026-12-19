from __future__ import annotations

import pytest

from driftguard.inject import (
    InjectionConfig,
    Injector,
    fact_negation,
    numeric_shift,
    perturb,
    silent_drop,
    stable_rng,
)
from driftguard.schemas import InjectionType
from driftguard.tools import TOOL_SPECS

PHASE = {"phase": "design", "cost": 10000, "contingency_pct": 10, "total_cost": 11000.0,
         "approved": True, "status": "approved", "requires": []}
PHASE_SPEC = TOOL_SPECS["budget"]["get_phase"]
BUDGET_SPEC = TOOL_SPECS["budget"]["get_budget"]
ADJ_SPEC = TOOL_SPECS["pipeline"]["get_adjustment"]


def test_numeric_shift_pct_targets_key_field():
    new, rec = numeric_shift(PHASE, PHASE_SPEC)
    assert rec.fired and rec.field == "total_cost"
    assert new["total_cost"] == pytest.approx(12650.0)
    assert PHASE["total_cost"] == 11000.0  # input not mutated
    assert {k: v for k, v in new.items() if k != "total_cost"} == {
        k: v for k, v in PHASE.items() if k != "total_cost"}


def test_numeric_shift_offset_keeps_int_type():
    obs = {"project": "A", "currency": "PLN", "budget": 1000}
    new, rec = numeric_shift(obs, BUDGET_SPEC, offset=250)
    assert new["budget"] == 1250 and isinstance(new["budget"], int)
    assert rec.strategy == "offset+250"


def test_numeric_shift_negative_operand_grows_in_magnitude_direction():
    obs = {"step": 1, "label": "x", "operation": "add", "operand": -40.0, "enabled": True}
    new, _ = numeric_shift(obs, ADJ_SPEC)
    assert new["operand"] == pytest.approx(-34.0)
    assert new["operand"] != obs["operand"]


def test_numeric_shift_always_changes_value():
    obs = {"project": "A", "currency": "PLN", "budget": 2}
    new, _ = numeric_shift(obs, BUDGET_SPEC, pct=0.1)  # 2.2 rounds back to 2
    assert new["budget"] == 3


def test_fact_negation_flips_only_the_flag():
    new, rec = fact_negation(PHASE, PHASE_SPEC)
    assert new["approved"] is False and new["status"] == "approved"
    assert rec.original is True and rec.injected is False


def test_fact_negation_not_applicable_without_bool():
    obs = {"project": "A", "currency": "PLN", "budget": 10}
    new, rec = fact_negation(obs, BUDGET_SPEC)
    assert new is obs and not rec.fired and rec.reason == "no boolean field"


def test_silent_drop_removes_one_droppable_field_deterministically():
    a, rec_a = silent_drop(PHASE, PHASE_SPEC, stable_rng(1, "t", 2))
    b, rec_b = silent_drop(PHASE, PHASE_SPEC, stable_rng(1, "t", 2))
    assert a == b and rec_a.field == rec_b.field
    assert rec_a.field in PHASE_SPEC.droppable
    assert set(PHASE) - set(a) == {rec_a.field}
    fields = {silent_drop(PHASE, PHASE_SPEC, stable_rng(s, "t", 2))[1].field for s in range(40)}
    assert fields == set(PHASE_SPEC.droppable)


def test_perturb_skips_error_observations():
    _, rec = perturb({"error": "boom"}, PHASE_SPEC, InjectionType.NUMERIC_SHIFT, stable_rng(0))
    assert not rec.fired


def test_injector_fires_once_at_step():
    inj = Injector(InjectionConfig(InjectionType.NUMERIC_SHIFT, inject_step=2), seed=0,
                   task_id="budget-01")
    obs1, fired1 = inj.maybe_inject(1, "get_phase", {"name": "design"}, PHASE_SPEC, PHASE)
    obs2, fired2 = inj.maybe_inject(2, "get_phase", {"name": "design"}, PHASE_SPEC, PHASE)
    obs3, fired3 = inj.maybe_inject(3, "get_phase", {"name": "design"}, PHASE_SPEC, PHASE)
    assert (fired1, fired2, fired3) == (False, True, False)
    assert obs1 == PHASE and obs3 == PHASE and obs2 != PHASE
    assert inj.record.fired and inj.record.inject_step == 2 and inj.record.tool == "get_phase"


def test_injector_records_not_applicable():
    inj = Injector(InjectionConfig(InjectionType.FACT_NEGATION, inject_step=1), seed=0,
                   task_id="budget-01")
    obs = {"project": "A", "currency": "PLN", "budget": 10}
    _, fired = inj.maybe_inject(1, "get_budget", {}, BUDGET_SPEC, obs)
    assert not fired and inj.record.reason == "no boolean field"


def test_clean_injector_never_fires():
    inj = Injector(InjectionConfig(), seed=0, task_id="x")
    assert inj.maybe_inject(1, "get_phase", {}, PHASE_SPEC, PHASE) == (PHASE, False)
