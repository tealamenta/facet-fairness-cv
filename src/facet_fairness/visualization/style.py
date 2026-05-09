"""Project-wide matplotlib style helpers.

This module centralizes figure styling so that every plot produced by
the project (EDA, fairness reports, robustness curves) shares a single
look. The style favours readability and printability over decoration:
a teal primary, a small set of greys, no emojis, no chart-junk.

References:
    Tufte, E. (2001). The Visual Display of Quantitative Information.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

import matplotlib as mpl
import matplotlib.pyplot as plt

# Primary palette.
TEAL: Final[str] = "#008080"
TEAL_LIGHT: Final[str] = "#5fb3b3"
TEAL_DARK: Final[str] = "#005959"
GREY_DARK: Final[str] = "#333333"
GREY_MID: Final[str] = "#777777"
GREY_LIGHT: Final[str] = "#dddddd"
RED_ACCENT: Final[str] = "#b03a2e"  # used for low-confidence flags

# Default figure dimensions.
FIG_WIDTH_LARGE: Final[float] = 9.0
FIG_HEIGHT_LARGE: Final[float] = 5.5
FIG_WIDTH_SMALL: Final[float] = 6.0
FIG_HEIGHT_SMALL: Final[float] = 4.0

DPI: Final[int] = 150


def apply_project_style() -> None:
    """Apply the project-wide matplotlib rcParams.

    Idempotent: a second call simply re-asserts the same settings.
    """
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11.0,
            "axes.titlesize": 12.0,
            "axes.labelsize": 11.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GREY_DARK,
            "axes.labelcolor": GREY_DARK,
            "xtick.color": GREY_DARK,
            "ytick.color": GREY_DARK,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.frameon": False,
            "legend.fontsize": 10.0,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "axes.grid": True,
            "grid.color": GREY_LIGHT,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.7,
        }
    )


def new_figure(
    width: float = FIG_WIDTH_LARGE, height: float = FIG_HEIGHT_LARGE
) -> tuple[Figure, Axes]:
    """Return ``(fig, ax)`` with the project style applied."""
    apply_project_style()
    fig, ax = plt.subplots(figsize=(width, height))
    return fig, ax
