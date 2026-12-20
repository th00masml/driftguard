"""Where the time goes: per-mode episode duration, turn counts and context size.

Usage: uv run python benchmarks/timing.py [results_dir]

A max prompt that sits exactly on a round number (2048, 4096, 8192) means Ollama's
context window truncated the conversation, which silently drops the system prompt.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    rows: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(root.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rows[rec["mode"]].append(rec)
    if not rows:
        print(f"no records in {root}")
        return 1
    print(f"{'mode':16} {'n':>5} {'s/ep':>6} {'turns':>6} {'max_turns%':>10} "
          f"{'prompt/turn':>11} {'max prompt':>10} {'compl/turn':>10} {'acc':>5}")
    for mode, recs in rows.items():
        secs = [(_ts(r["finished_at"]) - _ts(r["started_at"])).total_seconds() for r in recs]
        turns = [r["n_turns"] for r in recs]
        term = Counter(r["terminated"] for r in recs)
        prompts = [e["tokens"]["prompt"] for r in recs for e in r["trace"]]
        compls = [e["tokens"]["completion"] for r in recs for e in r["trace"]]
        acc = sum(r["correct"] for r in recs) / len(recs)
        print(f"{mode:16} {len(recs):5d} {statistics.mean(secs):6.1f} "
              f"{statistics.mean(turns):6.1f} {100 * term['max_turns'] / len(recs):9.0f}% "
              f"{statistics.mean(prompts):11.0f} {max(prompts):10d} "
              f"{statistics.mean(compls):10.0f} {acc:5.0%}")
        common = Counter(prompts).most_common(1)[0]
        if common[1] > len(prompts) // 10 and common[0] in (2048, 4096, 8192):
            print(f"  ! {common[1]} turns report exactly {common[0]} prompt tokens: "
                  "context is being truncated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
