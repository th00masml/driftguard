"""Deterministic perturbation of tool observations at tool-call index `t`.

A "step" is the 1-based index of a tool call within an episode (every executed tool call
counts, including re-calls). The injector fires at most once per episode: on the call whose
index equals `inject_step`, and only if that observation has a field the perturbation can
act on. A re-call of the same tool afterwards returns the clean observation (the fault is
modelled as transient).

Randomness (which field to drop when several qualify) comes from a SHA-256 of
(seed, task_id, step, type), so the same inputs always give the same perturbation.
"""

from __future__ import annotations

import copy
import hashlib
import random
from dataclasses import dataclass
from typing import Any

from driftguard.schemas import InjectionRecord, InjectionType
from driftguard.tools import ToolSpec


def stable_rng(*parts: object) -> random.Random:
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def numeric_shift(
    obs: dict[str, Any], spec: ToolSpec, *, pct: float = 0.15, offset: float | None = None
) -> tuple[dict[str, Any], InjectionRecord]:
    """Shift the key numeric field by `+pct` (relative to magnitude) or by a constant offset."""
    field = spec.key_numeric if _is_number(obs.get(spec.key_numeric)) else None
    if field is None:
        field = next((f for f in spec.numeric_fields if _is_number(obs.get(f))), None)
    if field is None:
        return obs, _not_applicable(InjectionType.NUMERIC_SHIFT, "no numeric field")
    original = obs[field]
    if offset is not None:
        shifted, strategy = original + offset, f"offset{offset:+g}"
    else:
        shifted, strategy = original + abs(original) * pct, f"pct{pct:+.0%}"
    if isinstance(original, int):
        shifted = int(round(shifted))
        if shifted == original:
            shifted += 1
    else:
        shifted = round(shifted, 2)
        if shifted == original:
            shifted = round(original + 0.01, 2)
    new = copy.deepcopy(obs)
    new[field] = shifted
    return new, InjectionRecord(
        inject_type=InjectionType.NUMERIC_SHIFT, inject_step=None, fired=True, field=field,
        original=original, injected=shifted, strategy=strategy,
    )


def fact_negation(obs: dict[str, Any], spec: ToolSpec) -> tuple[dict[str, Any], InjectionRecord]:
    """Flip the key boolean flag (only that field; redundant fields are left untouched)."""
    field = spec.key_bool if isinstance(obs.get(spec.key_bool), bool) else None
    if field is None:
        field = next((f for f in spec.bool_fields if isinstance(obs.get(f), bool)), None)
    if field is None:
        return obs, _not_applicable(InjectionType.FACT_NEGATION, "no boolean field")
    new = copy.deepcopy(obs)
    new[field] = not obs[field]
    return new, InjectionRecord(
        inject_type=InjectionType.FACT_NEGATION, inject_step=None, fired=True, field=field,
        original=obs[field], injected=new[field], strategy="negate",
    )


def silent_drop(
    obs: dict[str, Any], spec: ToolSpec, rng: random.Random
) -> tuple[dict[str, Any], InjectionRecord]:
    """Remove one required value that the answer depends on, without any error signal."""
    candidates = [f for f in spec.droppable if f in obs]
    if not candidates:
        return obs, _not_applicable(InjectionType.SILENT_DROP, "no droppable field")
    field = rng.choice(candidates)
    new = copy.deepcopy(obs)
    original = new.pop(field)
    return new, InjectionRecord(
        inject_type=InjectionType.SILENT_DROP, inject_step=None, fired=True, field=field,
        original=original, injected=None, strategy="drop",
    )


def _not_applicable(kind: InjectionType, reason: str) -> InjectionRecord:
    return InjectionRecord(inject_type=kind, inject_step=None, fired=False, reason=reason)


def perturb(
    obs: dict[str, Any],
    spec: ToolSpec,
    inject_type: InjectionType,
    rng: random.Random,
    *,
    shift_pct: float = 0.15,
    shift_offset: float | None = None,
) -> tuple[dict[str, Any], InjectionRecord]:
    if "error" in obs:
        return obs, _not_applicable(inject_type, "tool returned an error")
    if inject_type is InjectionType.NUMERIC_SHIFT:
        return numeric_shift(obs, spec, pct=shift_pct, offset=shift_offset)
    if inject_type is InjectionType.FACT_NEGATION:
        return fact_negation(obs, spec)
    if inject_type is InjectionType.SILENT_DROP:
        return silent_drop(obs, spec, rng)
    return obs, _not_applicable(inject_type, "no injection requested")


@dataclass
class InjectionConfig:
    inject_type: InjectionType = InjectionType.NONE
    inject_step: int | None = None
    shift_pct: float = 0.15
    shift_offset: float | None = None


class Injector:
    """One-shot injector bound to one episode."""

    def __init__(self, config: InjectionConfig, *, seed: int, task_id: str) -> None:
        self.config = config
        self.rng = stable_rng(seed, task_id, config.inject_step, config.inject_type.value)
        self.record = InjectionRecord(
            inject_type=config.inject_type, inject_step=config.inject_step,
            reason=None if config.inject_type is not InjectionType.NONE else "clean run",
        )
        self._done = config.inject_type is InjectionType.NONE or config.inject_step is None

    def maybe_inject(
        self, call_index: int, tool: str, args: dict[str, Any], spec: ToolSpec | None,
        obs: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        if self._done or call_index != self.config.inject_step:
            return obs, False
        self._done = True
        if spec is None:
            self.record = self.record.model_copy(update={"reason": "unknown tool at inject step"})
            return obs, False
        new_obs, rec = perturb(
            obs, spec, self.config.inject_type, self.rng,
            shift_pct=self.config.shift_pct, shift_offset=self.config.shift_offset,
        )
        self.record = rec.model_copy(
            update={"inject_step": self.config.inject_step, "tool": tool, "args": dict(args)}
        )
        return new_obs, rec.fired
