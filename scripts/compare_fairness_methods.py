"""CLI to compare baseline vs fairness methods (Phase 3.E.5).

Reads the per-method evaluation JSONs produced by:
  - Phase 2.G   : evaluate_baseline.py    -> outputs/baseline/<TS>/
  - Phase 3.E.2 : train_reweighted.py + evaluate (manual)
  - Phase 3.E.3 : train_adversarial.py + evaluate (manual)
  - Phase 3.E.4 : apply_equalized_odds.py -> outputs/equalized_odds/<TS>/

Each method directory must contain three JSONs (with the canonical
schema of Phase 2.G):

  evaluation_overall.json
  evaluation_per_group.json
  evaluation_bootstrap.json

The script aggregates these into one comparison table
(reports/comparison_table.json) and produces three publication-ready
figures (reports/figures/):
  - fairness_comparison.png : grouped bars of accuracy and gap.
  - pareto_front.png        : accuracy vs gap, one point per method.
  - per_group_recalls.png   : per-race gender accuracy, 4-panel grid.

Methods missing from disk are silently skipped, so this script can be
run incrementally: first against baseline only, then once additional
methods are evaluated.

The ordering of methods in figures and tables is canonical:
    baseline -> reweighted -> adversarial -> equalized_odds
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import matplotlib.pyplot as plt
import numpy as np
import typer
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from facet_fairness.utils.logging import configure_logging  # noqa: E402

DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

# Canonical method order for tables and figures.
METHOD_ORDER: tuple[str, ...] = (
    "baseline",
    "reweighted",
    "adversarial",
    "equalized_odds",
)
METHOD_DISPLAY_NAMES: dict[str, str] = {
    "baseline": "Baseline",
    "reweighted": "Reweighted (KC)",
    "adversarial": "Adversarial (GRL)",
    "equalized_odds": "Equalized Odds",
}

# Race labels matching the FairFace ordering used in Phase 1.
RACE_LABELS: tuple[str, ...] = (
    "East Asian",
    "Indian",
    "Black",
    "White",
    "Middle Eastern",
    "Latino_Hispanic",
    "Southeast Asian",
)

app = typer.Typer(add_completion=False, no_args_is_help=False)


@dataclass(frozen=True, slots=True)
class MethodResults:
    """Aggregated evaluation outputs for a single method."""

    name: str
    overall: dict[str, Any]
    per_group: dict[str, Any]
    bootstrap: dict[str, Any]


_REQUIRED_EVAL_JSONS: tuple[str, ...] = (
    "evaluation_overall.json",
    "evaluation_per_group.json",
    "evaluation_bootstrap.json",
)


def _find_latest_run(method_dir: Path) -> Path | None:
    """Return the latest timestamped subdirectory containing all eval JSONs.

    Subdirectories are expected to be named ``YYYYMMDD_HHMMSS``. We
    iterate from newest to oldest and return the first one that has
    a complete set of evaluation JSONs, so half-finished runs (e.g.
    interrupted training, debug iterations) are silently skipped.
    """
    if not method_dir.is_dir():
        return None
    candidates = sorted((p for p in method_dir.iterdir() if p.is_dir()), reverse=True)
    for candidate in candidates:
        if all((candidate / fname).is_file() for fname in _REQUIRED_EVAL_JSONS):
            return candidate
    return None


def _load_method_results(method: str, outputs_dir: Path) -> MethodResults | None:
    """Load the three evaluation JSONs for ``method`` from its latest run.

    Returns ``None`` if the method directory does not exist or any of
    the three required JSONs is missing.
    """
    method_dir = outputs_dir / method
    run_dir = _find_latest_run(method_dir)
    if run_dir is None:
        logger.warning("No runs found for method '{}'", method)
        return None

    overall_path = run_dir / "evaluation_overall.json"
    per_group_path = run_dir / "evaluation_per_group.json"
    bootstrap_path = run_dir / "evaluation_bootstrap.json"

    if not all(p.is_file() for p in (overall_path, per_group_path, bootstrap_path)):
        logger.warning(
            "Method '{}' run {} is missing one of the required JSONs; skipping.",
            method,
            run_dir.name,
        )
        return None

    return MethodResults(
        name=method,
        overall=json.loads(overall_path.read_text()),
        per_group=json.loads(per_group_path.read_text()),
        bootstrap=json.loads(bootstrap_path.read_text()),
    )


def _extract_gender_accuracy(
    overall: dict[str, Any],
) -> tuple[float | None, float | None, float | None]:
    """Return ``(point, lower, upper)`` of gender accuracy from either schema.

    Phase 2.G evaluation_overall.json uses a nested schema:
      {"gender": {"accuracy": {"point": ..., "lower": ..., "upper": ...}}}
    Phase 3.E.4 (apply_equalized_odds.py) and similar use a flat schema:
      {"accuracy": ..., "accuracy_ci_low": ..., "accuracy_ci_high": ...}
    We try both transparently.
    """
    gender_block = overall.get("gender")
    if isinstance(gender_block, dict):
        acc = gender_block.get("accuracy")
        if isinstance(acc, dict):
            return acc.get("point"), acc.get("lower"), acc.get("upper")
    # Flat schema fallback.
    return (
        overall.get("accuracy"),
        overall.get("accuracy_ci_low"),
        overall.get("accuracy_ci_high"),
    )


def _build_comparison_table(results: list[MethodResults]) -> dict[str, Any]:
    """Aggregate per-method dicts into one table."""
    table: dict[str, Any] = {"methods": [], "metrics": {}}
    for r in results:
        display = METHOD_DISPLAY_NAMES.get(r.name, r.name)
        acc_point, acc_lower, acc_upper = _extract_gender_accuracy(r.overall)
        table["methods"].append(
            {
                "key": r.name,
                "display": display,
                "n_test": r.overall.get("n_test_samples"),
                "gender_accuracy": acc_point,
                "gender_accuracy_ci_low": acc_lower,
                "gender_accuracy_ci_high": acc_upper,
                "race_gender_gap": r.bootstrap.get("observed"),
                "gap_observed": r.bootstrap.get("observed"),
                "gap_ci_lower": r.bootstrap.get("ci_lower"),
                "gap_ci_upper": r.bootstrap.get("ci_upper"),
                "gap_p_value": r.bootstrap.get("p_value_zero"),
            }
        )
    return table


def _plot_fairness_comparison(results: list[MethodResults], output_path: Path) -> None:
    """Two-panel bar chart: gender accuracy and race-gender gap per method."""
    methods = [METHOD_DISPLAY_NAMES.get(r.name, r.name) for r in results]
    accuracies = [_extract_gender_accuracy(r.overall)[0] or float("nan") for r in results]
    gaps = [r.bootstrap.get("observed", float("nan")) for r in results]

    fig, (ax_acc, ax_gap) = plt.subplots(1, 2, figsize=(12, 5))

    bars1 = ax_acc.bar(methods, accuracies, color="steelblue")
    ax_acc.set_ylabel("Gender accuracy (test set)")
    ax_acc.set_ylim(0.0, 1.0)
    ax_acc.set_title("Overall accuracy by method")
    for bar, val in zip(bars1, accuracies, strict=True):
        ax_acc.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.01,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    bars2 = ax_gap.bar(methods, gaps, color="coral")
    ax_gap.set_ylabel("Race x Gender accuracy gap (max - min over races)")
    ax_gap.set_title("Fairness gap by method (lower = fairer)")
    for bar, val in zip(bars2, gaps, strict=True):
        ax_gap.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.002,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    for ax in (ax_acc, ax_gap):
        ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_pareto_front(results: list[MethodResults], output_path: Path) -> None:
    """Scatter of (gap, accuracy) with one labeled point per method."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for r in results:
        gap = r.bootstrap.get("observed", float("nan"))
        acc = _extract_gender_accuracy(r.overall)[0] or float("nan")
        display = METHOD_DISPLAY_NAMES.get(r.name, r.name)
        ax.scatter(gap, acc, s=120)
        ax.annotate(
            display,
            xy=(gap, acc),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=10,
        )

    ax.set_xlabel("Race x Gender accuracy gap (lower = fairer)")
    ax.set_ylabel("Gender accuracy (higher = more accurate)")
    ax.set_title("Accuracy vs Fairness trade-off (Pareto view)")
    ax.grid(visible=True, alpha=0.3)

    # Annotate the ideal corner.
    ax.annotate(
        "ideal",
        xy=(0.0, 1.0),
        xytext=(15, -15),
        textcoords="offset points",
        fontsize=9,
        color="green",
        arrowprops={"arrowstyle": "->", "color": "green", "alpha": 0.5},
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_per_group_recalls(results: list[MethodResults], output_path: Path) -> None:
    """4-panel grid: per-race gender accuracy with Wilson CIs, one panel per method."""
    n_methods = len(results)
    if n_methods == 0:
        logger.warning("No methods to plot.")
        return

    fig, axes = plt.subplots(1, n_methods, figsize=(4 * n_methods, 5), sharey=True, squeeze=False)
    axes = axes[0]

    race_names = list(RACE_LABELS)
    x_positions = np.arange(len(race_names))

    for ax, r in zip(axes, results, strict=True):
        per_group = r.per_group  # mapping {race_idx_str: {n, accuracy, ci_low, ci_high}}
        accuracies: list[float] = []
        ci_lows: list[float] = []
        ci_highs: list[float] = []
        for race_idx in range(len(race_names)):
            cell = per_group.get(str(race_idx))
            if cell is None:
                accuracies.append(float("nan"))
                ci_lows.append(float("nan"))
                ci_highs.append(float("nan"))
                continue
            accuracies.append(float(cell.get("accuracy", float("nan"))))
            ci_lows.append(float(cell.get("ci_low", float("nan"))))
            ci_highs.append(float(cell.get("ci_high", float("nan"))))

        accuracies_np = np.array(accuracies)
        err_low = accuracies_np - np.array(ci_lows)
        err_high = np.array(ci_highs) - accuracies_np

        ax.bar(x_positions, accuracies_np, color="steelblue", alpha=0.85)
        ax.errorbar(
            x_positions,
            accuracies_np,
            yerr=[err_low, err_high],
            fmt="none",
            ecolor="black",
            capsize=3,
        )
        ax.set_xticks(x_positions)
        ax.set_xticklabels(race_names, rotation=45, ha="right", fontsize=8)
        ax.set_title(METHOD_DISPLAY_NAMES.get(r.name, r.name), fontsize=10)
        ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Gender accuracy")
    fig.suptitle("Per-race gender accuracy with 95% Wilson CIs", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@app.command()
def main(
    outputs_dir: Annotated[
        Path, typer.Option("--outputs-dir", help="Root containing per-method runs.")
    ] = DEFAULT_OUTPUTS_DIR,
    reports_dir: Annotated[
        Path, typer.Option("--reports-dir", help="Where to write tables and figures.")
    ] = DEFAULT_REPORTS_DIR,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Reduce log verbosity.")] = False,
) -> None:
    """Aggregate per-method evaluations into one comparison report."""
    configure_logging("WARNING" if quiet else "INFO")

    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("FAIRNESS METHOD COMPARISON (Phase 3.E.5)")
    logger.info("=" * 60)
    logger.info("Outputs root : {}", outputs_dir)
    logger.info("Reports root : {}", reports_dir)

    # 1. Load all available methods.
    results: list[MethodResults] = []
    for method in METHOD_ORDER:
        r = _load_method_results(method, outputs_dir)
        if r is not None:
            results.append(r)
            logger.info("Loaded method '{}'", method)

    if not results:
        logger.error("No methods found under {}; nothing to compare.", outputs_dir)
        raise typer.Exit(code=1)

    # 2. Build and write the comparison table.
    table = _build_comparison_table(results)
    table_path = reports_dir / "comparison_table.json"
    table_path.write_text(json.dumps(table, indent=2))
    logger.info("Wrote {}", table_path)

    # 3. Generate figures.
    fairness_path = figures_dir / "fairness_comparison.png"
    _plot_fairness_comparison(results, fairness_path)
    logger.info("Wrote {}", fairness_path)

    pareto_path = figures_dir / "pareto_front.png"
    _plot_pareto_front(results, pareto_path)
    logger.info("Wrote {}", pareto_path)

    per_group_path = figures_dir / "per_group_recalls.png"
    _plot_per_group_recalls(results, per_group_path)
    logger.info("Wrote {}", per_group_path)

    # 4. Print a summary log.
    logger.info("=" * 60)
    logger.info("Comparison complete: {} methods", len(results))
    for entry in table["methods"]:
        logger.info(
            "  {:<20} acc={:.4f}  gap={:.4f}  p={:.4f}",
            entry["display"],
            (
                entry.get("gender_accuracy")
                if entry.get("gender_accuracy") is not None
                else float("nan")
            ),
            entry.get("gap_observed") or float("nan"),
            entry.get("gap_p_value") or float("nan"),
        )
    logger.info("=" * 60)


if __name__ == "__main__":
    app()
