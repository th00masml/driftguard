"""How long the running ablation still needs, from the episodes finished recently.

Usage: uv run python benchmarks/eta.py [results_dir] [total_episodes] [window_minutes]
Defaults: results, 1440 (30 tasks x 3 modes x 16 cells), 15.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    total = int(sys.argv[2]) if len(sys.argv) > 2 else 1440
    window = timedelta(minutes=float(sys.argv[3]) if len(sys.argv) > 3 else 15)
    shas: dict[str, list[datetime]] = {}
    for path in root.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = datetime.fromisoformat(r["finished_at"].replace("Z", "+00:00"))
            shas.setdefault(r["tasks_sha256"], []).append(ts)
    if not shas:
        print(f"no records in {root}")
        return 1
    done = max(shas.values(), key=len)  # the current tasks file has the most records
    now = datetime.now(UTC)
    recent = [t for t in done if now - t <= window]
    print(f"{len(done)}/{total} episodes done, {len(recent)} in the last "
          f"{window.total_seconds() / 60:.0f} min")
    if not recent:
        print("nothing finished in the window: is the run still going?")
        return 0
    rate = len(recent) / (window.total_seconds() / 60)
    left = max(0, total - len(done)) / rate
    print(f"~{rate:.1f} episodes/min, ~{left / 60:.1f} h left")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
