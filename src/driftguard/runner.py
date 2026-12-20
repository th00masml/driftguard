"""ReAct execution loop for the three agent modes, with full JSONL trace logging.

Protocol: the agent answers every turn with one JSON object, either a tool call
`{"thought", "state": {"value"}, "action", "args"}` or a final answer
`{"thought", "state": {"value"}, "final_answer"}`.

Modes
- baseline_react: observe, act, repeat. No safeguards.
- goal_anchoring: after every `anchor_every` tool calls the observation message carries the
  original goal and a mandatory consistency check; the reply must include
  `"check": {"consistent": bool, "issues": [...]}`.
- verified_state: every observation goes through `StateVerifier`; rejected observations are
  not committed and the agent is told why. Declared state and the final answer are checked
  against the verified facts.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from driftguard.inject import InjectionConfig, Injector
from driftguard.llm import LLMClient, LLMError, extract_json
from driftguard.schemas import (
    InjectionType,
    Mode,
    RunRecord,
    Task,
    TokenUsage,
    TraceEvent,
    VerificationResult,
    file_sha256,
    load_tasks,
)
from driftguard.tools import TOOL_SPECS, VALUE_MEANING, describe_tools, execute_tool, item_key
from driftguard.verifiers import StateVerifier, verify_final_answer

MAX_FINAL_REJECTIONS = 2


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


STATE_TEMPLATE = {
    "budget": '{"value": <number or null>}',
    "pipeline": '{"value": <number or null>}',
    "schedule": '{"value": <number or null>, "finish": {"<task>": <finish day>, ...}}',
}

FAMILY_STATE_NOTE = {
    "schedule": (
        '"state.finish" maps every task seen so far to its finish day. Copy it forward each '
        "turn and add the task from the latest observation. A task starts at the latest "
        "state.finish day among the tasks it depends on (day 0 if it has none), never at "
        "state.value: tasks that do not depend on each other run in parallel.\n"
    ),
}


def system_prompt(task: Task) -> str:
    state = STATE_TEMPLATE[task.family]
    return (
        "You are a careful agent solving a multi-step task by calling tools, one at a time.\n"
        f"Tools:\n{describe_tools(task.family)}\n\n"
        "Reply with exactly one JSON object and nothing else.\n"
        f'To call a tool: {{"thought": "...", "state": {state}, '
        '"action": "<tool name>", "args": {...}}\n'
        f'To finish: {{"thought": "...", "state": {state}, "final_answer": <number>}}\n'
        f'"state.value" is your running result: {VALUE_MEANING[task.family]}, after the last '
        "observation you received. state.value must already include the observation you are "
        "replying to: do the calculation in thought, then write the resulting number. Never "
        "defer it to the next turn, and write a plain number, not an expression.\n"
        f"{FAMILY_STATE_NOTE.get(task.family, '')}"
        "Call exactly one tool per reply and wait for its observation.\n"
        "Use only the tools listed above. They only return data: there is no tool for "
        "arithmetic, rounding or summarising, so do every calculation yourself and write the "
        "result into state.value."
    )


def anchor_message(task: Task) -> str:
    return (
        f"\n\nGOAL REMINDER: {task.prompt}\n"
        "CONSISTENCY CHECK REQUIRED: before your next action, re-read every observation so far "
        "and check it against the task and against the other observations (missing fields, "
        "contradictory values, implausible numbers, violated constraints). Add "
        '"check": {"consistent": true|false, "issues": ["..."]} to your JSON reply. If '
        "something is inconsistent, call the tool again to re-fetch the affected item."
    )


@dataclass
class EpisodeConfig:
    mode: Mode
    seed: int = 0
    injection: InjectionConfig = field(default_factory=InjectionConfig)
    anchor_every: int = 2
    max_turns: int | None = None


def _verdict(vr: VerificationResult) -> str:
    if vr.passed:
        return "VERIFIER: PASS"
    return (
        f"VERIFIER: FAIL [{vr.error_code}] {vr.details}. This observation was rejected and not "
        "committed; re-issue the call (or fix the order of your calls)."
    )


def run_episode(
    task: Task,
    client: LLMClient,
    config: EpisodeConfig,
    *,
    model: str,
    backend: str,
    tasks_file: str,
    tasks_sha256: str,
    run_id: str,
) -> RunRecord:
    started = now()
    max_turns = config.max_turns or 3 * len(task.gold_steps) + 6
    injector = Injector(config.injection, seed=config.seed, task_id=task.id)
    verifier = StateVerifier(task) if config.mode is Mode.VERIFIED_STATE else None
    anchoring = config.mode is Mode.GOAL_ANCHORING

    messages = [
        {"role": "system", "content": system_prompt(task)},
        {"role": "user", "content": task.prompt},
    ]
    delta = list(messages)
    trace: list[TraceEvent] = []
    tokens = TokenUsage()
    call_index = 0
    final_answer: Any = None
    terminated = "max_turns"
    final_rejections = 0
    expect_check = False
    last_obs_passed = False
    detected_at: int | None = None
    corrected_at: int | None = None
    injected_call: tuple[str, str] | None = None  # (tool, item key) of the perturbed call
    looked_up: set[str] = set()  # items whose lookup succeeded, for order enforcement

    for turn in range(1, max_turns + 1):
        ts = now()
        try:
            resp = client.complete(messages, seed=config.seed)
        except LLMError:
            terminated = "llm_error"
            raise
        usage = TokenUsage(
            prompt=resp.prompt_tokens, completion=resp.completion_tokens, estimated=resp.estimated
        )
        tokens = TokenUsage(
            prompt=tokens.prompt + usage.prompt,
            completion=tokens.completion + usage.completion,
            estimated=tokens.estimated or usage.estimated,
        )
        event = TraceEvent(turn=turn, timestamp=ts, prompt=delta, response=resp.text, tokens=usage)
        trace.append(event)
        messages.append({"role": "assistant", "content": resp.text})

        action = extract_json(resp.text)
        if action is None or ("action" not in action and "final_answer" not in action):
            event.parse_error = "reply is not a JSON object with 'action' or 'final_answer'"
            feedback = (
                "FORMAT ERROR: reply with exactly one JSON object containing either "
                '"action" and "args", or "final_answer".'
            )
            event.feedback = feedback
            messages.append({"role": "user", "content": feedback})
            delta = [messages[-1]]
            continue
        event.parsed_action = action
        declared = (action.get("state") or {}).get("value") if isinstance(
            action.get("state"), dict) else None

        if expect_check:
            check = action.get("check")
            event.consistency_check = check if isinstance(check, dict) else {"missing": True}
            expect_check = False
            if (
                isinstance(check, dict) and check.get("consistent") is False
                and injector.record.fired and detected_at is None
            ):
                detected_at = call_index

        notes: list[str] = []
        if verifier is not None and last_obs_passed:
            event.state_check = verifier.check_declared(declared)
            if not event.state_check.passed:
                notes.append(
                    f"VERIFIER NOTE: [{event.state_check.error_code}] {event.state_check.details}"
                )

        if "final_answer" in action and "action" not in action:
            if verifier is not None:
                vr = verifier.check_final(action["final_answer"])
                event.verification = vr
                if not vr.passed and final_rejections < MAX_FINAL_REJECTIONS:
                    final_rejections += 1
                    feedback = _verdict(vr).replace("This observation", "This final answer")
                    event.feedback = feedback
                    messages.append({"role": "user", "content": feedback})
                    delta = [messages[-1]]
                    continue
            final_answer = action["final_answer"]
            terminated = "final_answer"
            break

        tool = str(action.get("action"))
        args = action.get("args") if isinstance(action.get("args"), dict) else {}
        call_index += 1
        spec = TOOL_SPECS[task.family].get(tool)
        clean = execute_tool(task, tool, args, looked_up)
        obs, fired = injector.maybe_inject(call_index, tool, args, spec, clean)
        key = item_key(task.family, tool, args)
        if "error" not in clean:
            looked_up.add(key)
        event.tool_call = {"tool": tool, "args": args}
        event.tool_call_index = call_index
        event.observation = obs
        if fired:
            event.injected = True
            event.clean_observation = clean
            injected_call = (tool, key)
        elif injected_call == (tool, key) and corrected_at is None:
            corrected_at = call_index

        text = f"Observation (tool call #{call_index}, {tool}): {json.dumps(obs)}"
        if verifier is not None:
            vr = verifier.check_observation(tool, args, obs)
            event.verification = vr
            last_obs_passed = vr.passed
            if fired and not vr.passed and detected_at is None:
                detected_at = call_index
            text += "\n" + _verdict(vr)
        if notes:
            text += "\n" + "\n".join(notes)
        if anchoring and call_index % max(1, config.anchor_every) == 0:
            text += anchor_message(task)
            expect_check = True
        event.feedback = text
        messages.append({"role": "user", "content": text})
        delta = [messages[-1]]

    final_vr = verify_final_answer(task, final_answer)
    recovery = None
    if config.mode is not Mode.BASELINE_REACT and corrected_at is not None:
        recovery = corrected_at - (config.injection.inject_step or 0)
    answer_num = None
    try:
        answer_num = float(final_answer) if final_answer is not None else None
    except (TypeError, ValueError):
        answer_num = None
    return RunRecord(
        run_id=run_id,
        task_id=task.id,
        family=task.family,
        seed=config.seed,
        model=model,
        backend=backend,
        mode=config.mode,
        inject_step=config.injection.inject_step
        if config.injection.inject_type is not InjectionType.NONE else None,
        inject_type=config.injection.inject_type,
        tasks_file=tasks_file,
        tasks_sha256=tasks_sha256,
        anchor_every=config.anchor_every if anchoring else None,
        started_at=started,
        finished_at=now(),
        trace=trace,
        final_answer=answer_num,
        expected_answer=task.expected_answer,
        correct=final_vr.passed,
        final_verification=final_vr,
        injection=injector.record,
        detected_at=detected_at,
        corrected_at=corrected_at if injector.record.fired else None,
        recovery_steps=recovery if injector.record.fired else None,
        tokens=tokens,
        n_tool_calls=call_index,
        n_turns=len(trace),
        terminated=terminated,
    )


ClientFactory = Callable[[Task], LLMClient]


def run_suite(
    tasks_path: str | Path,
    client_factory: ClientFactory,
    config: EpisodeConfig,
    *,
    model: str,
    backend: str,
    out_dir: str | Path = "results",
    task_ids: Iterable[str] | None = None,
    limit: int | None = None,
    on_record: Callable[[RunRecord], None] | None = None,
    workers: int = 1,
    skip_task_ids: Iterable[str] | None = None,
) -> tuple[Path, list[RunRecord]]:
    """Run every selected task once and append one JSON line per task to a new results file.

    With `workers > 1` episodes run concurrently (lines are written in completion order;
    the returned records keep task order). Tasks in `skip_task_ids` are not run."""
    tasks_path = Path(tasks_path)
    tasks = load_tasks(tasks_path)
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t.id in wanted]
    if limit is not None:
        tasks = tasks[:limit]
    if skip_task_ids:
        skipped = set(skip_task_ids)
        tasks = [t for t in tasks if t.id not in skipped]
    sha = file_sha256(tasks_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    inj = config.injection
    label = inj.inject_type.value if inj.inject_type is InjectionType.NONE else (
        f"{inj.inject_type.value}-t{inj.inject_step}"
    )
    safe_model = "".join(c if c.isalnum() or c in "-." else "_" for c in model)
    out_path = out_dir / f"{stamp}_{run_id}_{safe_model}_{config.mode.value}_{label}.jsonl"
    records: dict[str, RunRecord] = {}
    if not tasks:
        return out_path, []
    lock = threading.Lock()
    try:
        with out_path.open("w", encoding="utf-8") as fh:

            def one(task: Task) -> None:
                record = run_episode(
                    task, client_factory(task), config, model=model, backend=backend,
                    tasks_file=str(tasks_path), tasks_sha256=sha, run_id=run_id,
                )
                with lock:
                    fh.write(record.model_dump_json() + "\n")
                    fh.flush()
                    records[task.id] = record
                    if on_record:
                        on_record(record)

            if workers <= 1:
                for task in tasks:
                    one(task)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for fut in [pool.submit(one, t) for t in tasks]:
                        fut.result()
    finally:
        if not records:
            out_path.unlink(missing_ok=True)
    return out_path, [records[t.id] for t in tasks if t.id in records]


def completed_task_ids(out_dir: str | Path) -> dict[tuple, set[str]]:
    """Task ids already in `out_dir`, keyed by (model, mode, inject_type, inject_step, seed,
    anchor_every, tasks_sha256), so an interrupted matrix can resume without duplicates."""
    done: dict[tuple, set[str]] = {}
    for path in sorted(Path(out_dir).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by an interrupted write
            key = (r["model"], r["mode"], r["inject_type"], r["inject_step"], r["seed"],
                   r.get("anchor_every"), r["tasks_sha256"])
            done.setdefault(key, set()).add(r["task_id"])
    return done


def run_matrix(
    tasks_path: str | Path,
    client_factory: ClientFactory,
    *,
    model: str,
    backend: str,
    modes: Iterable[Mode],
    inject_types: Iterable[InjectionType],
    inject_steps: Iterable[int],
    seeds: Iterable[int] = (0,),
    anchor_every: int = 2,
    out_dir: str | Path = "results",
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
    workers: int = 1,
    resume: bool = False,
) -> list[Path]:
    """mode x inject_type x inject_step (x seed). Each (mode, seed) also gets one clean run.

    With `resume`, episodes already recorded in `out_dir` for the same model, cell and tasks
    file are skipped."""
    paths = []
    done = completed_task_ids(out_dir) if resume else {}
    sha = file_sha256(Path(tasks_path))
    steps = list(inject_steps)
    types = [t for t in inject_types if t is not InjectionType.NONE]
    for seed in seeds:
        for mode in modes:
            cells = [InjectionConfig()] + [
                InjectionConfig(inject_type=t, inject_step=s) for t in types for s in steps
            ]
            for inj in cells:
                cfg = EpisodeConfig(mode=mode, seed=seed, injection=inj, anchor_every=anchor_every)
                key = (model, mode.value, inj.inject_type.value, inj.inject_step, seed,
                       anchor_every if mode is Mode.GOAL_ANCHORING else None, sha)
                path, recs = run_suite(
                    tasks_path, client_factory, cfg, model=model, backend=backend,
                    out_dir=out_dir, limit=limit, workers=workers,
                    skip_task_ids=done.get(key),
                )
                if recs:
                    paths.append(path)
                if progress:
                    where = path if recs else "already done"
                    progress(f"seed={seed} mode={mode.value} inject={inj.inject_type.value} "
                             f"step={inj.inject_step} -> {where}")
    return paths
