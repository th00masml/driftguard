"""Markdown table + one PNG figure from a directory of results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from driftguard.metrics import compute_metrics, load_records, markdown_table  # noqa: E402
from driftguard.schemas import InjectionType, MetricsRow, Mode, RunRecord  # noqa: E402

MODE_COLORS = {
    Mode.BASELINE_REACT: "#5B6770",
    Mode.GOAL_ANCHORING: "#D08A2E",
    Mode.VERIFIED_STATE: "#2E7DBF",
}
MODE_STYLE = {
    Mode.BASELINE_REACT: {"marker": "o", "ls": "-"},
    Mode.GOAL_ANCHORING: {"marker": "s", "ls": "--"},
    Mode.VERIFIED_STATE: {"marker": "^", "ls": "-"},
}
PERTURBATIONS = [InjectionType.NUMERIC_SHIFT, InjectionType.FACT_NEGATION,
                 InjectionType.SILENT_DROP]


def plot_report(rows: list[MetricsRow], out_path: str | Path) -> Path:
    """Perturbed accuracy vs inject_step, one panel per perturbation type, one line per mode.
    The clean accuracy of each mode is drawn as a dotted line of the same colour."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    models = sorted({r.model for r in rows})
    fig, axes = plt.subplots(
        len(models), 3, figsize=(13, 3.8 * len(models)), squeeze=False, sharey=True
    )
    for i, model in enumerate(models):
        model_rows = [r for r in rows if r.model == model]
        clean = {r.mode: r.clean_accuracy for r in model_rows
                 if r.inject_type is InjectionType.NONE}
        for j, kind in enumerate(PERTURBATIONS):
            ax = axes[i][j]
            steps: set[int] = set()
            for mode in Mode:
                pts = sorted(
                    (r.inject_step, r.perturbed_accuracy) for r in model_rows
                    if r.mode is mode and r.inject_type is kind
                    and r.perturbed_accuracy is not None and r.inject_step is not None
                )
                if pts:
                    xs, ys = zip(*pts, strict=True)
                    ax.plot(xs, ys, lw=2, ms=6, color=MODE_COLORS[mode], label=mode.value,
                            **MODE_STYLE[mode])
                    steps.update(xs)
                if clean.get(mode) is not None:
                    ax.axhline(clean[mode], ls=":", lw=1, color=MODE_COLORS[mode], alpha=0.6)
            if steps:
                ax.set_xticks(sorted(steps))
            ax.set_title(f"{kind.value}" + (f" ({model})" if len(models) > 1 else ""))
            ax.set_xlabel("inject_step (tool-call index)")
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("accuracy after injection")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.text(0.5, 0.005, "dotted: clean accuracy of the same mode", ha="center", fontsize=9,
             color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def build_report(records: list[RunRecord], plot_path: str | Path) -> tuple[str, Path]:
    summary = markdown_table(compute_metrics(records, by_step=False))
    by_step = compute_metrics(records, by_step=True)
    detail = markdown_table([r for r in by_step if r.inject_type is not InjectionType.NONE])
    text = f"## Summary (all inject steps)\n\n{summary}\n\n## Per inject step\n\n{detail}\n"
    return text, plot_report(by_step, plot_path)


def report_from_dir(input_path: str | Path, plot_path: str | Path) -> tuple[str, Path]:
    records = load_records(input_path)
    if not records:
        raise FileNotFoundError(f"no run records found under {input_path}")
    return build_report(records, plot_path)
