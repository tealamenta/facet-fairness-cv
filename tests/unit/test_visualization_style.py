"""Smoke tests for the visualization style module."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for CI/headless

import matplotlib.pyplot as plt

from facet_fairness.visualization.style import (
    DPI,
    GREY_DARK,
    TEAL,
    TEAL_DARK,
    apply_project_style,
    new_figure,
)


class TestApplyStyle:
    def test_apply_project_style_is_idempotent(self) -> None:
        apply_project_style()
        first_dpi = matplotlib.rcParams["figure.dpi"]
        apply_project_style()
        second_dpi = matplotlib.rcParams["figure.dpi"]
        assert first_dpi == second_dpi == DPI

    def test_new_figure_returns_fig_and_ax(self) -> None:
        fig, ax = new_figure(width=4.0, height=3.0)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        assert fig.get_size_inches()[0] == 4.0
        assert fig.get_size_inches()[1] == 3.0
        plt.close(fig)


class TestPalette:
    def test_palette_is_hex_strings(self) -> None:
        for color in (TEAL, TEAL_DARK, GREY_DARK):
            assert isinstance(color, str)
            assert color.startswith("#")
            assert len(color) == 7
