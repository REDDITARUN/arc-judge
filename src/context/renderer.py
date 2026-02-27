"""Render ARC grids as color-coded PNG images, returned as base64 strings."""

from __future__ import annotations

import base64
import io
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

matplotlib.use("Agg")

ARC_PALETTE_HEX = [
    "#000000",  # 0 black
    "#0074D9",  # 1 blue
    "#FF4136",  # 2 red
    "#2ECC40",  # 3 green
    "#FFDC00",  # 4 yellow
    "#AAAAAA",  # 5 gray
    "#F012BE",  # 6 magenta
    "#FF851B",  # 7 orange
    "#7FDBFF",  # 8 cyan
    "#870C25",  # 9 maroon
]

ARC_CMAP = ListedColormap(ARC_PALETTE_HEX)


def render_grid(grid: list[list[int]], cell_size: int = 40) -> str:
    """Render a single grid as a base64-encoded PNG string."""
    arr = np.array(grid, dtype=int)
    rows, cols = arr.shape

    fig_w = cols * cell_size / 100
    fig_h = rows * cell_size / 100
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    ax.imshow(arr, cmap=ARC_CMAP, vmin=0, vmax=9, aspect="equal")
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(which="both", length=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.05, dpi=100)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def render_pair(pair: dict[str, Any], cell_size: int = 40) -> dict[str, str]:
    """Render an input/output pair as base64 PNG strings.

    Returns dict with keys: image_input, and optionally image_output.
    """
    result: dict[str, str] = {}
    result["image_input"] = render_grid(pair["input"], cell_size)
    if "output" in pair:
        result["image_output"] = render_grid(pair["output"], cell_size)
    return result


def render_task_context(
    task: dict[str, Any], cell_size: int = 40
) -> dict[str, Any]:
    """Render all grids in a task (train pairs + test inputs) as base64 images.

    Returns:
        {
            "train": [{"image_input": ..., "image_output": ...}, ...],
            "test":  [{"image_input": ...}, ...]
        }
    """
    return {
        "train": [render_pair(p, cell_size) for p in task["train"]],
        "test": [render_pair(p, cell_size) for p in task["test"]],
    }
