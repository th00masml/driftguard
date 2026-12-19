# driftguard

A small, reproducible benchmark for one question: when a multi-step LLM agent receives one bad tool observation early in a ReAct loop, does the error survive to the final answer, and which defence stops it?

Multi-step agents tend to fail on small early mistakes. A wrong number at step 2, a negated flag, a silently missing value: the agent builds on it and the final result is wrong. driftguard runs 30 tasks with hard dependencies between steps, injects one controlled fault into the tool observation at step `t`, and compares three strategies on identical tasks and seeds:

| mode | what it does |
|---|---|
| `baseline_react` | plain ReAct loop, no safeguards |
| `goal_anchoring` | every `k` tool calls the observation carries the original goal and a mandatory consistency check (`"check": {"consistent": bool, "issues": [...]}`) |
| `verified_state` | every observation passes a deterministic verifier (schema, cross-field invariants, constraint checks in Python and z3). Rejected observations are not committed; the agent's declared state and final answer are held to the verified facts |

No LLM-as-a-judge is used anywhere: correctness is an exact / tolerance match against a precomputed answer.

<p align="center">
  <img src="docs/propagation.svg" width="100%" alt="Animated pixel-art manga panels. In three lanes (baseline_react, goal_anchoring, verified_state) a data packet hops across tool calls T1 to T5 towards the answer. At T3 lightning injects a numeric_shift and the packet turns red. In baseline_react the corruption spreads through T4 and T5 and the answer is wrong. In goal_anchoring the checkpoint after T4 notices it, the packet goes back to T3, is re-fetched clean and reaches a correct answer one step late. In verified_state a seal stamps T3 immediately, the observation is re-fetched in place and the answer is correct.">
</p>

<sub>The whole loop in one picture: a fault injected at tool call t=3, then what each mode does with it. Timing follows the harness (goal_anchoring checks every k=2 calls, verified_state rejects the observation as soon as it arrives). It illustrates the mechanism; how often a real model actually catches the fault is what the benchmark measures.</sub>

## Tasks

`benchmarks/tasks.jsonl` holds 30 tasks, 10 per family, 5 to 8 tool calls each. `benchmarks/generate_tasks.py` rebuilds the file byte-for-byte (a test checks this).

| family | tools | answer | state carried between steps |
|---|---|---|---|
| `budget` | `get_budget()`, `get_phase(name)` | remaining budget | budget minus every approved phase's `total_cost`, phases taken in dependency order |
| `schedule` | `get_task(name)` | makespan in days | finish day per task, start = latest finish of its dependencies |
| `pipeline` | `get_initial()`, `get_adjustment(step)` | final parameter value | value after each enabled multiply/add, rounded to 2 decimals per step |

Each line has `id`, `prompt`, `expected_answer`, `gold_steps` (tool, args, observation and state after each step), `constraints` (precedence, state bounds, operand ranges) and the `world` the simulated tools read from. `tests/test_tasks.py` replays every gold path through the tools, recomputes the answer a second, independent way, runs every verifier on it and uses z3 to prove each dependency graph admits a valid order.

## Injected faults

A step is the 1-based index of a tool call in the episode. The injector fires once, on call `t`:

- `numeric_shift`: the key number of the observation (`total_cost`, `effective_duration_days`, `operand`, initial `budget`/`value`) goes up by 15% of its magnitude, or by a constant with `--shift-offset`.
- `fact_negation`: the key boolean (`approved`, `resource_available`, `enabled`) is flipped. Redundant fields such as `status` are left alone, which is what makes the fault detectable by an invariant check.
- `silent_drop`: one required value the answer depends on is removed, with no error signal.

If the observation at step `t` has nothing to perturb (for example `fact_negation` on `get_budget`), the run is logged with `injection.fired = false` and a reason, and it is excluded from perturbed metrics. Which field gets dropped is drawn from a SHA-256 of `(seed, task_id, step, type)`.

## Install and reproduce

```bash
uv sync
```

```bash
ollama pull qwen2.5:14b
```

One setting over the whole suite (writes `results/<timestamp>_<run>_<model>_<mode>_<inject>.jsonl` and prints a metrics table):

```bash
uv run driftguard run --mode baseline_react --model qwen2.5:14b --inject-step 2 --inject-type numeric_shift
```

Clean run of the same mode (needed for `clean_accuracy` and for attributing failures to the injection):

```bash
uv run driftguard run --mode baseline_react --model qwen2.5:14b --inject-type none
```

Full matrix, 3 modes x (1 clean + 3 fault types x steps 1-5), then table and figure:

```bash
uv run python experiments/run_ablation.py --model qwen2.5:14b --json-mode
```

Table to stdout and `docs/report.png` from any results directory:

```bash
uv run driftguard report --input results/
```

Useful flags: `--base-url` (any OpenAI-compatible endpoint, default `http://localhost:11434/v1`, or `DRIFTGUARD_BASE_URL`), `--api-key`, `--seed`, `--temperature` (default 0), `--json-mode`, `--anchor-every` (default 2), `--limit N`, `--task-id ID`, `--steps`, `--seeds`. `--backend mock` swaps the model for a scripted agent so the whole pipeline runs offline (see Limitations).

Tests and lint:

```bash
uv run pytest && uv run ruff check .
```

## What gets logged

Every JSONL line is one episode: `seed`, `model`, `backend`, `mode`, `inject_step`, `inject_type`, `tasks_sha256` of the task file, the injection record (field, original and injected value), and the full trace. Each trace event holds the messages added since the previous turn (`prompt`; concatenating `prompt` and `response` over the events rebuilds the full context), the raw `response`, the parsed action, the tool call, the observation the agent saw, the clean observation when it was perturbed, verifier verdicts, consistency checks, token usage and a timestamp.

## Metrics

Grouped by model, mode, fault type and step:

- `clean_accuracy`: accuracy of the mode's clean runs.
- `perturbed_accuracy`: accuracy over runs where the injection fired.
- `error_survival_rate`: share of fired runs whose final answer is wrong. If a clean run of the same (model, mode, seed, task) exists and was itself wrong, that task is left out, so failures the agent makes anyway are not blamed on the injection.
- `recovery_steps`: tool-call index of the first re-fetch of the perturbed item minus `t`, averaged over runs that re-fetched it (`goal_anchoring`, `verified_state` only).
- `detection_rate`: share of fired runs where the fault was flagged, by a verifier rejection or a `consistent: false` check.
- `tokens_per_correct_task`: prompt + completion tokens of the whole group divided by the number of correct answers.

## Results

_No model results yet. Run the ablation and paste the summary table here._

<!-- results-table -->

![perturbed accuracy by inject step](docs/report.png)

## Limitations

- The faults are transient: re-calling the tool returns the clean observation. This is the recovery path for both defences, so the benchmark measures detect-and-refetch, not reasoning around a persistent bad source.
- `verified_state` can only catch what the observations make checkable. Tools return some redundant fields (`status`, `effective_duration_days` next to `duration_days`) and tasks declare ranges, so most `budget` and `schedule` faults are detectable while a shifted `pipeline` operand that stays inside its range is not. Detection rates reflect this design choice, not a general property of verifiers.
- The redundancy cuts both ways: an agent that reads `effective_duration_days` never notices a negated `resource_available`, so `fact_negation` on `schedule` mostly has no effect on the answer.
- The verifier tells the agent the verified state value on a mismatch. That is a strong signal and makes `verified_state` an upper bound on what deterministic state checking can buy.
- 30 synthetic tasks in three arithmetic-heavy families. They test error propagation, not domain knowledge, and small models also fail the arithmetic itself, which is why survival is computed against paired clean runs.
- One seed by default. With `temperature=0` many OpenAI-compatible servers are close to deterministic, but not guaranteed to be; use `--seeds 0 1 2` for variance.
- Token counts come from the server's `usage` field; when it is missing they are estimated as characters / 4 and the record is marked `estimated`.
- `--backend mock` is a scripted test double that follows the gold plan, trusts every observation and only notices missing fields in consistency checks. Its numbers validate the harness and say nothing about any model.
