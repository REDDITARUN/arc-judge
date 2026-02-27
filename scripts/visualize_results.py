#!/usr/bin/env python3
"""Visualize a task's input/output and the solver's prediction side by side.

Usage:
    python -m scripts.visualize_results <task_id> [--result results/<file>.json]
"""

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.context.loader import get_task_path, load_task
from src.context.renderer import ARC_CMAP


def plot_grid(ax, grid, title=""):
    arr = np.array(grid, dtype=int)
    ax.imshow(arr, cmap=ARC_CMAP, vmin=0, vmax=9, aspect="equal")
    rows, cols = arr.shape
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("task_id")
    parser.add_argument("--data-path", default="./ARC-AGI-2/data")
    parser.add_argument("--result", default=None, help="Path to result JSON")
    parser.add_argument("--output", default=None, help="Save figure to path")
    args = parser.parse_args()

    task_path = get_task_path(args.task_id, args.data_path)
    task = load_task(task_path)

    prediction = None
    if args.result:
        with open(args.result) as f:
            result_data = json.load(f)
        prediction = result_data.get("final_answer")

    n_train = len(task["train"])
    n_test = len(task["test"])
    has_prediction = prediction is not None

    cols = 2
    rows = n_train + n_test
    fig, axes = plt.subplots(rows, cols + (1 if has_prediction else 0), figsize=(4 * (cols + (1 if has_prediction else 0)), 3 * rows))

    if rows == 1:
        axes = [axes]

    for i, pair in enumerate(task["train"]):
        plot_grid(axes[i][0], pair["input"], f"Train {i+1} Input")
        plot_grid(axes[i][1], pair["output"], f"Train {i+1} Output")
        if has_prediction and cols + 1 <= len(axes[i]):
            axes[i][2].axis("off")

    for i, pair in enumerate(task["test"]):
        row_idx = n_train + i
        plot_grid(axes[row_idx][0], pair["input"], f"Test {i+1} Input")
        plot_grid(axes[row_idx][1], pair["output"], f"Test {i+1} Expected")
        if has_prediction:
            plot_grid(axes[row_idx][2], prediction, f"Test {i+1} Predicted")

    fig.suptitle(f"Task: {args.task_id}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if args.output:
        fig.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"Saved to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
