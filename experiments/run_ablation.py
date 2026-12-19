"""Run the full ablation matrix (mode x inject_type x inject_step), then write the Markdown
table to stdout and the figure to docs/report.png.

    uv run python experiments/run_ablation.py --model qwen2.5:14b
    uv run python experiments/run_ablation.py --model mock --backend mock --out results/mock

Accepts the same flags as `driftguard ablate`. Results go to a fresh directory per model by
default so the report is not mixed with earlier runs.
"""

from __future__ import annotations

import sys

from driftguard.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--out" not in argv:
        model = argv[argv.index("--model") + 1] if "--model" in argv else "model"
        safe = "".join(c if c.isalnum() or c in "-." else "_" for c in model)
        argv += ["--out", f"results/ablation_{safe}"]
    sys.exit(main(["ablate", *argv]))
