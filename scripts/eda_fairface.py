"""Exploratory Data Analysis script for FairFace.

Produces a small set of publication-quality figures summarising the
dataset bias audit (race / gender / age distributions and intersectional
disparity). The figures are written to ``reports/figures`` as PNG files
suitable for inclusion in the LaTeX analysis note.

Usage:
    python scripts/eda_fairface.py
    python scripts/eda_fairface.py --rebuild-report
    python scripts/eda_fairface.py --figures-dir custom/path
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

import matplotlib.pyplot as plt
import numpy as np
import typer
from datasets import load_dataset
from loguru import logger

# Make sibling modules importable when running as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from facet_fairness.data.schema import (  # noqa: E402
    AGE_LABELS,
    GENDER_LABELS,
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_RACE_CLASSES,
    RACE_LABELS,
)
from facet_fairness.metrics.dataset_bias import (  # noqa: E402
    DatasetBiasReport,
    GroupRepresentation,
    IntersectionalReport,
    build_dataset_bias_report,
)
from facet_fairness.utils.logging import configure_logging  # noqa: E402
from facet_fairness.visualization.style import (  # noqa: E402
    GREY_MID,
    RED_ACCENT,
    TEAL,
    TEAL_DARK,
    apply_project_style,
    new_figure,
)

DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_REPORT_PATH = DEFAULT_FIGURES_DIR / "dataset_bias_report.json"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "fairface" / "hf_cache_0_25"
DEFAULT_HF_REVISION = "54d573cdb8b5af490ba8da9da2799628f6e5c496"

LOW_CONFIDENCE_THRESHOLD = 50

app = typer.Typer(add_completion=False, no_args_is_help=False)


def build_report_from_cache(cache_dir: Path) -> DatasetBiasReport:
    """Compute a fresh DatasetBiasReport from the HuggingFace cache."""
    logger.info("Loading FairFace from {} ...", cache_dir)
    ds = load_dataset(
        "HuggingFaceM4/FairFace",
        name="0.25",
        revision=DEFAULT_HF_REVISION,
        cache_dir=str(cache_dir),
        download_mode="reuse_dataset_if_exists",
    )
    train = ds["train"]
    n = len(train)
    logger.info("Pool size: {:,}. Extracting labels...", n)
    race_labels = [int(train[i]["race"]) for i in range(n)]
    gender_labels = [int(train[i]["gender"]) for i in range(n)]
    age_labels = [int(train[i]["age"]) for i in range(n)]
    return build_dataset_bias_report(
        labels_per_attribute={
            "race": race_labels,
            "gender": gender_labels,
            "age": age_labels,
        },
        cardinalities={
            "race": NUM_RACE_CLASSES,
            "gender": NUM_GENDER_CLASSES,
            "age": NUM_AGE_CLASSES,
        },
    )


def save_report(report: DatasetBiasReport, path: Path) -> None:
    """Persist the report as JSON next to the figures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2))
    logger.info("Saved report to {}", path)


def _plot_horizontal_bars(
    *,
    ax: Axes,
    labels: list[str],
    values: list[float],
    title: str,
    xlabel: str,
    color: str = TEAL,
) -> None:
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=color, edgecolor=TEAL_DARK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=10, color="black")
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" {value:.1%}" if isinstance(value, float) else f" {value:,.0f}",
            va="center",
            ha="left",
            fontsize=9,
            color=GREY_MID,
        )
    ax.margins(x=0.12)


def fig_race_distribution(rep: GroupRepresentation) -> Figure:
    """Horizontal bar plot of the race distribution."""
    fig, ax = new_figure(width=8, height=4.5)
    sorted_items = sorted(rep.ratios.items())
    labels = [RACE_LABELS[i] for i, _ in sorted_items]
    values = [v for _, v in sorted_items]
    _plot_horizontal_bars(
        ax=ax,
        labels=labels,
        values=values,
        title=f"Race distribution (Gini = {compute_gini_or_zero(rep):.3f})",
        xlabel="Share of total",
    )
    return fig


def fig_gender_distribution(rep: GroupRepresentation) -> Figure:
    """Horizontal bar plot of the gender distribution."""
    fig, ax = new_figure(width=6, height=2.5)
    sorted_items = sorted(rep.ratios.items())
    labels = [GENDER_LABELS[i] for i, _ in sorted_items]
    values = [v for _, v in sorted_items]
    _plot_horizontal_bars(
        ax=ax,
        labels=labels,
        values=values,
        title=f"Gender distribution (Gini = {compute_gini_or_zero(rep):.3f})",
        xlabel="Share of total",
    )
    return fig


def fig_age_distribution(rep: GroupRepresentation) -> Figure:
    """Horizontal bar plot of the age distribution."""
    fig, ax = new_figure(width=8, height=5)
    sorted_items = sorted(rep.ratios.items())
    labels = [AGE_LABELS[i] for i, _ in sorted_items]
    values = [v for _, v in sorted_items]
    _plot_horizontal_bars(
        ax=ax,
        labels=labels,
        values=values,
        title=f"Age distribution (Gini = {compute_gini_or_zero(rep):.3f})",
        xlabel="Share of total",
    )
    return fig


def compute_gini_or_zero(rep: GroupRepresentation) -> float:
    """Return the Gini coefficient of the representation (0 if trivial)."""
    from facet_fairness.metrics.dataset_bias import gini_coefficient

    return gini_coefficient(list(rep.counts.values()))


def fig_race_age_heatmap(inter: IntersectionalReport) -> Figure:
    """Heatmap of counts on the race x age plane (gender summed)."""
    apply_project_style()
    matrix = np.zeros((NUM_RACE_CLASSES, NUM_AGE_CLASSES), dtype=np.int64)
    age_idx = inter.attributes.index("age")
    race_idx = inter.attributes.index("race")
    for key, count in inter.counts.items():
        matrix[key[race_idx], key[age_idx]] += count

    fig, ax = plt.subplots(figsize=(9, 4.5))
    cmap = plt.get_cmap("YlGnBu")
    im = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(NUM_AGE_CLASSES))
    ax.set_yticks(np.arange(NUM_RACE_CLASSES))
    ax.set_xticklabels(AGE_LABELS, rotation=30, ha="right")
    ax.set_yticklabels(RACE_LABELS)
    ax.set_xlabel("Age group")
    ax.set_ylabel("Race")
    ax.set_title("Sample counts per (race, age) cell", loc="left", pad=10)

    for r in range(NUM_RACE_CLASSES):
        for a in range(NUM_AGE_CLASSES):
            count = matrix[r, a]
            text_color = "white" if count > matrix.max() / 2 else "black"
            ax.text(
                a,
                r,
                f"{count:,}",
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
            )
    fig.colorbar(im, ax=ax, label="Count")
    return fig


def fig_rarest_intersectional(
    inter: IntersectionalReport,
    *,
    top_k: int = 10,
    threshold: int = LOW_CONFIDENCE_THRESHOLD,
) -> Figure:
    """Bar plot of the ``top_k`` rarest intersectional cells."""
    apply_project_style()
    sorted_cells = sorted(inter.counts.items(), key=lambda kv: kv[1])[:top_k]
    labels: list[str] = []
    values: list[int] = []
    for key, count in sorted_cells:
        parts = []
        for i, attr in enumerate(inter.attributes):
            label_lookup = {
                "race": RACE_LABELS,
                "gender": GENDER_LABELS,
                "age": AGE_LABELS,
            }[attr]
            parts.append(label_lookup[key[i]])
        labels.append("  |  ".join(parts))
        values.append(count)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [RED_ACCENT if v < threshold else TEAL for v in values]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=colors, edgecolor=TEAL_DARK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Sample count")
    title = f"{top_k} rarest intersectional cells (threshold {threshold} = low-confidence)"
    ax.set_title(title, loc="left", pad=10)
    ax.axvline(threshold, color=GREY_MID, linestyle="--", linewidth=1)
    for bar, v in zip(bars, values, strict=True):
        ax.text(
            bar.get_width() + 1,
            bar.get_y() + bar.get_height() / 2,
            str(v),
            va="center",
            fontsize=9,
            color=GREY_MID,
        )
    return fig


def render_all_figures(report: DatasetBiasReport, out_dir: Path) -> list[Path]:
    """Render and save the standard set of EDA figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures: list[tuple[str, Figure]] = [
        ("eda_race_distribution.png", fig_race_distribution(report.per_attribute["race"])),
        ("eda_gender_distribution.png", fig_gender_distribution(report.per_attribute["gender"])),
        ("eda_age_distribution.png", fig_age_distribution(report.per_attribute["age"])),
    ]
    if report.intersectional is not None:
        figures.append(("eda_race_age_heatmap.png", fig_race_age_heatmap(report.intersectional)))
        figures.append(
            (
                "eda_rarest_intersectional.png",
                fig_rarest_intersectional(report.intersectional),
            )
        )

    saved: list[Path] = []
    for name, fig in figures:
        path = out_dir / name
        fig.savefig(path)
        plt.close(fig)
        logger.info("Saved figure: {}", path)
        saved.append(path)
    return saved


@app.command()
def main(
    rebuild_report: Annotated[
        bool,
        typer.Option(
            "--rebuild-report",
            help="Recompute the DatasetBiasReport from the HF cache.",
        ),
    ] = False,
    figures_dir: Annotated[
        Path,
        typer.Option(
            "--figures-dir",
            help="Output directory for PNG figures.",
        ),
    ] = DEFAULT_FIGURES_DIR,
    cache_dir: Annotated[
        Path,
        typer.Option(
            "--cache-dir",
            help="HuggingFace dataset cache directory.",
        ),
    ] = DEFAULT_CACHE_DIR,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Reduce log verbosity."),
    ] = False,
) -> None:
    """Run the EDA pipeline and produce figures."""
    configure_logging("WARNING" if quiet else "INFO")
    report_path = figures_dir / "dataset_bias_report.json"

    if rebuild_report or not report_path.exists():
        logger.info("Building DatasetBiasReport from HF cache...")
        report = build_report_from_cache(cache_dir)
        save_report(report, report_path)
    else:
        logger.info("Reusing cached report at {}", report_path)
        # Re-build from labels for full fidelity (the JSON discards the
        # original sequences); for figure rendering the JSON is enough,
        # but we want the live dataclass instances. Easiest: rebuild.
        report = build_report_from_cache(cache_dir)
        save_report(report, report_path)

    saved = render_all_figures(report, figures_dir)
    logger.info("Done. {} figures saved.", len(saved))


if __name__ == "__main__":
    app()
