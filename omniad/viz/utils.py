"""
Shared utilities for visualization module.
"""
from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt


def _save_or_show(fig: Any, path: str | None = None) -> None:
    """
    Save figure to file or show it interactively.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure object.
    path : str, optional
        Path to save the figure. If None, plt.show() is called.
    """
    if path is not None:
        fig.savefig(path, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)
