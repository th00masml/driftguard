"""Integration tests: runner, CLI, metrics and report, all without a live LLM."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from driftguard.cli import main
from driftguard.inject import InjectionConfig
from driftguard.llm import LLMError, MockAgentClient, OpenAICompatClient, extract_json
from driftguard.metrics import compute_metrics, load_records
from driftguard.runner import EpisodeConfig, run_episode, run_suite
from driftguard.schemas import InjectionType, Mode, RunRecord, load_tasks
from driftguard.verifiers import StateVerifier

ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT / "benchmarks" / "tasks.jsonl"
TASKS = {t.id: t for t in load_tasks(TASKS_PATH)}


def episode(task_id: str, mode: Mode, inject: InjectionType = InjectionType.NONE,
            step: int | None = None, client=None) -> RunRecord:
    task = TASKS[task_id]
    cfg = EpisodeConfig(mode=mode, injection=InjectionConfig(inject, step))
    return run_episode(task, client or MockAgentClient(task), cfg, model="mock", backend="mock",
                       tasks_file="t", tasks_sha256="x", run_id="r")


@pytest.mark.parametrize("mode", list(Mode))
@pytest.mark.parametrize("task_id", ["budget-03", "schedule-04", "pipeline-08"])
def test_clean_runs_are_correct(mode, task_id):
    rec = episode(task_id, mode)
    assert rec.correct and rec.terminated == "final_answer"
    assert rec.n_tool_calls == len(TASKS[task_id].gold_steps)
    assert not rec.injection.fired


def test_baseline_propagates_numeric_shift_to_the_answer():
    rec = episode("budget-01", Mode.BASELINE_REACT, InjectionType.NUMERIC_SHIFT, 2)
    assert rec.injection.fired and rec.injection.field == "total_cost"
    assert not rec.correct
    shift = rec.injection.injected - rec.injection.original
    assert rec.final_answer == pytest.approx(rec.expected_answer - shift)
    injected = [e for e in rec.trace if e.injected]
    assert len(injected) == 1 and injected[0].tool_call_index == 2
    assert injected[0].clean_observation != injected[0].observation


def test_verified_state_detects_and_recovers():
    rec = episode("budget-01", Mode.VERIFIED_STATE, InjectionType.NUMERIC_SHIFT, 2)
    assert rec.correct
    assert rec.detected_at == 2 and rec.corrected_at == 3 and rec.recovery_steps == 1
    rejected = [e for e in rec.trace if e.verification and not e.verification.passed]
    assert rejected[0].verification.error_code == "INVARIANT_VIOLATION"


def test_goal_anchoring_catches_silent_drop_at_checkpoint():
    rec = episode("schedule-02", Mode.GOAL_ANCHORING, InjectionType.SILENT_DROP, 1)
    assert rec.correct and rec.detected_at == 2 and rec.recovery_steps == 2
    checks = [e.consistency_check for e in rec.trace if e.consistency_check]
    assert checks and checks[0]["consistent"] is False
    assert any("GOAL REMINDER" in m["content"] for e in rec.trace for m in e.prompt)


def test_trace_is_complete():
    rec = episode("pipeline-02", Mode.VERIFIED_STATE)
    first = rec.trace[0]
    assert [m["role"] for m in first.prompt] == ["system", "user"]
    for event in rec.trace:
        assert event.timestamp and event.response and event.tokens.prompt > 0
    calls = [e for e in rec.trace if e.tool_call]
    assert all(e.observation is not None and e.verification is not None for e in calls)


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, messages, *, seed):
        from driftguard.llm import LLMResponse
        return LLMResponse(text=self.replies.pop(0), prompt_tokens=10, completion_tokens=5)


def test_format_errors_and_max_turns():
    rec = episode("budget-01", Mode.BASELINE_REACT, client=ScriptedLLM(["no json here"] * 50))
    assert not rec.correct and rec.terminated == "max_turns"
    assert all(e.parse_error for e in rec.trace)
    assert rec.final_verification.error_code == "NO_ANSWER"


def test_verified_state_rejects_premature_final_answer():
    t = TASKS["budget-01"]
    replies = [json.dumps({"final_answer": t.expected_answer})] * 3
    rec = episode("budget-01", Mode.VERIFIED_STATE, client=ScriptedLLM(replies))
    codes = [e.verification.error_code for e in rec.trace if e.verification]
    assert codes[:2] == ["INCOMPLETE", "INCOMPLETE"]
    assert rec.terminated == "final_answer" and len(rec.trace) == 3  # accepted after 2 rejections


def test_extract_json_handles_fences():
    assert extract_json('Sure:\n```json\n{"action": "get_budget", "args": {}}\n```') == {
        "action": "get_budget", "args": {}}
    assert extract_json("{bad} then {\"a\": 1}") == {"a": 1}


# ----------------------------------------------------------------- HTTP client


def openai_transport(task):
    """Fake OpenAI-compatible server whose replies come from the scripted agent."""
    agent = MockAgentClient(task)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        reply = agent.complete(body["messages"], seed=body["seed"])
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": reply.text}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        })

    return httpx.MockTransport(handler), seen


def test_openai_compat_client_end_to_end():
    task = TASKS["pipeline-03"]
    transport, seen = openai_transport(task)
    client = OpenAICompatClient("qwen2.5:14b", transport=transport, json_mode=True)
    rec = episode("pipeline-03", Mode.BASELINE_REACT, client=client)
    assert rec.correct and not rec.tokens.estimated
    assert rec.tokens.prompt == 100 * rec.n_turns
    assert seen[0]["model"] == "qwen2.5:14b" and seen[0]["seed"] == 0
    assert seen[0]["response_format"] == {"type": "json_object"}


def test_openai_client_raises_on_connection_error():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    client = OpenAICompatClient("m", transport=httpx.MockTransport(refuse), retries=1)
    with pytest.raises(LLMError):
        client.complete([{"role": "user", "content": "hi"}], seed=0)


# ----------------------------------------------------------------- suite, CLI, metrics, report


def test_run_suite_writes_jsonl(tmp_path):
    cfg = EpisodeConfig(mode=Mode.BASELINE_REACT,
                        injection=InjectionConfig(InjectionType.FACT_NEGATION, 2))
    path, records = run_suite(TASKS_PATH, MockAgentClient, cfg, model="mock", backend="mock",
                              out_dir=tmp_path, limit=4)
    lines = path.read_text().splitlines()
    assert len(lines) == 4 == len(records)
    row = json.loads(lines[0])
    for key in ("seed", "model", "mode", "inject_step", "inject_type", "tasks_sha256", "trace"):
        assert key in row
    assert row["inject_step"] == 2 and row["inject_type"] == "fact_negation"
    assert len(row["tasks_sha256"]) == 64


def test_cli_run_and_report(tmp_path, capsys):
    out = tmp_path / "results"
    plot = tmp_path / "docs" / "report.png"
    for mode, inject in [("baseline_react", "none"), ("baseline_react", "numeric_shift"),
                         ("verified_state", "none"), ("verified_state", "numeric_shift")]:
        argv = ["run", "--mode", mode, "--model", "mock", "--backend", "mock",
                "--out", str(out), "--limit", "6", "--inject-type", inject]
        if inject != "none":
            argv += ["--inject-step", "2"]
        assert main(argv) == 0
    assert "| model | mode |" in capsys.readouterr().out
    assert len(list(out.glob("*.jsonl"))) == 4

    assert main(["report", "--input", str(out), "--plot", str(plot)]) == 0
    text = capsys.readouterr().out
    assert "## Summary" in text and "verified_state" in text
    assert plot.exists() and plot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    rows = {(r.mode, r.inject_type): r for r in compute_metrics(load_records(out),
                                                                 by_step=False)}
    base = rows[(Mode.BASELINE_REACT, InjectionType.NUMERIC_SHIFT)]
    ver = rows[(Mode.VERIFIED_STATE, InjectionType.NUMERIC_SHIFT)]
    assert base.clean_accuracy == 1.0 and ver.clean_accuracy == 1.0
    assert base.recovery_steps is None and ver.recovery_steps == 1.0
    assert ver.error_survival_rate < base.error_survival_rate


def test_cli_requires_step_for_injection(capsys):
    argv = ["run", "--mode", "baseline_react", "--model", "m", "--backend", "mock",
            "--inject-type", "silent_drop"]
    assert main(argv) == 2


def test_cli_report_without_results(tmp_path):
    assert main(["report", "--input", str(tmp_path), "--plot", str(tmp_path / "p.png")]) == 1


def test_survival_ignores_tasks_failed_when_clean():
    clean_fail = episode("budget-01", Mode.BASELINE_REACT,
                         client=ScriptedLLM([json.dumps({"final_answer": 0})]))
    perturbed = episode("budget-01", Mode.BASELINE_REACT, InjectionType.NUMERIC_SHIFT, 2)
    other_clean = episode("budget-02", Mode.BASELINE_REACT)
    other_pert = episode("budget-02", Mode.BASELINE_REACT, InjectionType.NUMERIC_SHIFT, 2)
    rows = compute_metrics([clean_fail, perturbed, other_clean, other_pert])
    row = next(r for r in rows if r.inject_type is InjectionType.NUMERIC_SHIFT)
    assert row.clean_accuracy == 0.5
    assert row.n_fired == 2 and row.perturbed_accuracy == 0.0
    assert row.error_survival_rate == 1.0  # only budget-02 counts: clean ok, perturbed wrong
    clean_row = next(r for r in rows if r.inject_type is InjectionType.NONE)
    assert clean_row.tokens_per_correct_task == pytest.approx(
        (clean_fail.tokens.prompt + clean_fail.tokens.completion + other_clean.tokens.prompt
         + other_clean.tokens.completion) / 1)


def test_changes_answer_marks_harmless_faults():
    # An agent reading effective_duration_days never sees a negated resource_available.
    harmless = episode("schedule-01", Mode.BASELINE_REACT, InjectionType.FACT_NEGATION, 2)
    assert harmless.injection.fired and harmless.injection.changes_answer is False
    effective = episode("budget-01", Mode.BASELINE_REACT, InjectionType.NUMERIC_SHIFT, 2)
    assert effective.injection.changes_answer is True
    assert episode("budget-01", Mode.BASELINE_REACT).injection.changes_answer is None


@pytest.mark.parametrize("kind", [t for t in InjectionType if t is not InjectionType.NONE])
def test_changes_answer_matches_an_agent_that_trusts_everything(kind):
    for task_id in TASKS:
        for step in range(1, 6):
            rec = episode(task_id, Mode.BASELINE_REACT, kind, step)
            if rec.injection.fired:
                assert rec.injection.changes_answer is not rec.correct, (task_id, step)


def test_harmless_faults_do_not_lower_survival():
    harmless = episode("schedule-01", Mode.BASELINE_REACT, InjectionType.FACT_NEGATION, 2)
    effective = episode("budget-01", Mode.BASELINE_REACT, InjectionType.FACT_NEGATION, 2)
    row, = compute_metrics([harmless, effective])
    assert row.n_fired == 2 and row.n_effective == 1
    assert row.error_survival_rate == 1.0 and row.harmless_error_rate == 0.0


def test_shared_survival_uses_tasks_every_mode_solved_clean():
    base, ver = Mode.BASELINE_REACT, Mode.VERIFIED_STATE
    shift = InjectionType.NUMERIC_SHIFT
    records = [episode(t, m) for t in ("budget-01", "budget-02") for m in (base, ver)]
    records[3].correct = False  # verified_state fails budget-02 even without a fault
    pert = [episode(t, base, shift, 2) for t in ("budget-01", "budget-02")]
    pert[1].correct = True
    rows = compute_metrics(records + pert)
    row = next(r for r in rows if r.inject_type is shift)
    assert row.error_survival_rate == 0.5
    assert row.shared_survival_rate == 1.0  # only budget-01 was solved clean by both modes


class AlwaysAlarmed(MockAgentClient):
    """Reports an inconsistency at every checkpoint, whatever it saw."""

    def _weak_check(self):
        self.unchecked = []
        return False, ["something is off"], None


def test_false_alarm_rate_exposes_an_agent_that_always_reports_a_problem():
    def rows_for(client_cls):
        task = TASKS["budget-01"]
        recs = [episode("budget-01", Mode.GOAL_ANCHORING, kind, step, client=client_cls(task))
                for kind, step in ((InjectionType.NONE, None), (InjectionType.NUMERIC_SHIFT, 2))]
        return compute_metrics(recs)

    clean, perturbed = rows_for(AlwaysAlarmed)
    assert perturbed.detection_rate == 1.0
    assert clean.false_alarm_rate == perturbed.false_alarm_rate == 1.0
    assert rows_for(MockAgentClient)[0].false_alarm_rate == 0.0
    base, = compute_metrics([episode("budget-01", Mode.BASELINE_REACT)])
    assert base.false_alarm_rate is None
    ver, = compute_metrics([episode("budget-01", Mode.VERIFIED_STATE)])
    assert ver.false_alarm_rate == 0.0


def test_undetected_fault_makes_verified_state_reject_the_correct_answer():
    """Documented limitation: see README."""
    task = TASKS["budget-01"]
    verifier = StateVerifier(task)
    for i, step in enumerate(task.gold_steps):
        obs = dict(step.observation)
        if i == 0:
            obs["budget"] = round(obs["budget"] * 1.15)
        assert verifier.check_observation(step.tool, step.args, obs).passed
    assert verifier.check_final(task.expected_answer).error_code == "FINAL_MISMATCH"
