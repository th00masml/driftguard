"""Command line: `driftguard run | ablate | report`."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from driftguard.inject import InjectionConfig
from driftguard.llm import DEFAULT_BASE_URL, LLMError, MockAgentClient, OpenAICompatClient
from driftguard.metrics import compute_metrics, markdown_table
from driftguard.report import report_from_dir
from driftguard.runner import EpisodeConfig, run_matrix, run_suite
from driftguard.schemas import InjectionType, Mode

DEFAULT_TASKS = "benchmarks/tasks.jsonl"


def _client_factory(args: argparse.Namespace):
    if args.backend == "mock":
        return MockAgentClient
    client = OpenAICompatClient(
        args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        json_mode=args.json_mode,
    )
    return lambda _task: client


def _add_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="model name, e.g. qwen2.5:14b")
    p.add_argument("--backend", choices=["openai", "mock"], default="openai",
                   help="openai = any OpenAI-compatible endpoint; mock = scripted offline agent")
    p.add_argument("--base-url", default=os.environ.get("DRIFTGUARD_BASE_URL", DEFAULT_BASE_URL))
    p.add_argument("--api-key", default=os.environ.get("DRIFTGUARD_API_KEY", "ollama"))
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--json-mode", action="store_true",
                   help="send response_format=json_object (supported by Ollama)")
    p.add_argument("--tasks", default=DEFAULT_TASKS)
    p.add_argument("--out", default="results")
    p.add_argument("--anchor-every", type=int, default=2,
                   help="goal_anchoring: consistency check every k tool calls")
    p.add_argument("--limit", type=int, default=None, help="only the first N tasks")
    p.add_argument("--workers", type=int, default=1,
                   help="episodes in flight at once; match OLLAMA_NUM_PARALLEL")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="driftguard", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one mode / injection setting over the task suite")
    _add_backend_args(run)
    run.add_argument("--mode", type=Mode, choices=list(Mode), required=True)
    run.add_argument("--inject-step", type=int, default=None)
    run.add_argument("--inject-type", type=InjectionType, choices=list(InjectionType),
                     default=InjectionType.NONE)
    run.add_argument("--shift-pct", type=float, default=0.15)
    run.add_argument("--shift-offset", type=float, default=None,
                     help="numeric_shift: constant offset instead of a relative shift")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--task-id", action="append", dest="task_ids", default=None)

    ablate = sub.add_parser("ablate", help="run the mode x inject_type x inject_step matrix")
    _add_backend_args(ablate)
    ablate.add_argument("--modes", nargs="+", type=Mode, default=list(Mode))
    ablate.add_argument("--inject-types", nargs="+", type=InjectionType,
                        default=[InjectionType.NUMERIC_SHIFT, InjectionType.FACT_NEGATION,
                                 InjectionType.SILENT_DROP])
    ablate.add_argument("--steps", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ablate.add_argument("--seeds", nargs="+", type=int, default=[0])
    ablate.add_argument("--plot", default="docs/report.png")
    ablate.add_argument("--resume", action="store_true",
                        help="skip episodes already recorded in --out")

    report = sub.add_parser("report", help="markdown table + docs/report.png from results")
    report.add_argument("--input", default="results")
    report.add_argument("--plot", default="docs/report.png")
    return parser


def cmd_run(args: argparse.Namespace) -> int:
    if args.inject_type is not InjectionType.NONE and args.inject_step is None:
        print("error: --inject-step is required when --inject-type is set", file=sys.stderr)
        return 2
    config = EpisodeConfig(
        mode=args.mode,
        seed=args.seed,
        anchor_every=args.anchor_every,
        injection=InjectionConfig(
            inject_type=args.inject_type, inject_step=args.inject_step,
            shift_pct=args.shift_pct, shift_offset=args.shift_offset,
        ),
    )

    def progress(r):
        mark = "ok " if r.correct else "ERR"
        fired = "injected" if r.injection.fired else "clean"
        print(f"  [{mark}] {r.task_id:<12} answer={r.final_answer} expected={r.expected_answer} "
              f"({fired}, {r.n_tool_calls} calls)", flush=True)

    print(f"driftguard run: mode={args.mode.value} model={args.model} "
          f"inject={args.inject_type.value}@{args.inject_step} seed={args.seed}")
    out_path, records = run_suite(
        args.tasks, _client_factory(args), config, model=args.model, backend=args.backend,
        out_dir=args.out, task_ids=args.task_ids, limit=args.limit, on_record=progress,
        workers=args.workers,
    )
    print(f"\nwrote {len(records)} records to {out_path}\n")
    print(markdown_table(compute_metrics(records)))
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    run_matrix(
        args.tasks, _client_factory(args), model=args.model, backend=args.backend,
        modes=args.modes, inject_types=args.inject_types, inject_steps=args.steps,
        seeds=args.seeds, anchor_every=args.anchor_every, out_dir=args.out, limit=args.limit,
        progress=lambda msg: print(msg, flush=True), workers=args.workers,
        resume=args.resume,
    )
    text, plot = report_from_dir(args.out, args.plot)
    print("\n" + text)
    print(f"plot written to {plot}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    try:
        text, plot = report_from_dir(args.input, args.plot)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(text)
    print(f"plot written to {plot}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"run": cmd_run, "ablate": cmd_ablate, "report": cmd_report}
    try:
        return handlers[args.command](args)
    except LLMError as exc:
        print(f"error: LLM backend unreachable or failing: {exc}\n"
              f"Is the endpoint at {getattr(args, 'base_url', '?')} running? "
              "Use --backend mock for an offline dry run.", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
