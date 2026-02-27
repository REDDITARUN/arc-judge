#!/usr/bin/env python3
"""Preview exactly what context the LLMs receive for a given task.

Renders grid images to a PNG file and prints decoded + encoded text.

Usage:
    python scripts/test_context.py 00576224
    python scripts/test_context.py 00576224 --data-path ./ARC-AGI/data
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import base64
import io

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

from src.context.loader import get_task_path, load_task
from src.context.decoder import decode_grid, encode_grid, format_pair
from src.context.renderer import ARC_CMAP, render_grid


def plot_grid_on_ax(ax, grid, title=""):
    arr = np.array(grid, dtype=int)
    rows, cols = arr.shape
    ax.imshow(arr, cmap=ARC_CMAP, vmin=0, vmax=9, aspect="equal")
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11, fontweight="bold")


def main():
    parser = argparse.ArgumentParser(description="Preview LLM context for an ARC task")
    parser.add_argument("task_id", help="ARC task ID (hex string)")
    parser.add_argument("--data-path", default="./ARC-AGI-2/data")
    parser.add_argument("--output", default=None, help="Save overview image to path (default: results/<task_id>_context.png)")
    args = parser.parse_args()

    task_path = get_task_path(args.task_id, args.data_path)
    task = load_task(task_path)

    n_train = len(task["train"])
    n_test = len(task["test"])
    total_rows = n_train + n_test

    print("=" * 70)
    print(f"  TASK: {args.task_id}")
    print(f"  Train pairs: {n_train}   Test cases: {n_test}")
    print("=" * 70)

    # --- Text context (what gets sent as text) ---
    for i, pair in enumerate(task["train"]):
        fp = format_pair(pair, i, "Training Example")
        print(f"\n{'─' * 50}")
        print(f"  {fp['label']}")
        print(f"{'─' * 50}")

        print(f"\n  DECODED INPUT (color names):")
        for line in fp["decoded_input"].split("\n"):
            print(f"    {line}")

        print(f"\n  ENCODED INPUT (numbers):")
        for line in fp["encoded_input"].split("\n"):
            print(f"    {line}")

        if "decoded_output" in fp:
            print(f"\n  DECODED OUTPUT (color names):")
            for line in fp["decoded_output"].split("\n"):
                print(f"    {line}")

            print(f"\n  ENCODED OUTPUT (numbers):")
            for line in fp["encoded_output"].split("\n"):
                print(f"    {line}")

    for i, pair in enumerate(task["test"]):
        fp = format_pair(pair, i, "Test Input")
        print(f"\n{'─' * 50}")
        print(f"  {fp['label']}")
        print(f"{'─' * 50}")

        print(f"\n  DECODED INPUT (color names):")
        for line in fp["decoded_input"].split("\n"):
            print(f"    {line}")

        print(f"\n  ENCODED INPUT (numbers):")
        for line in fp["encoded_input"].split("\n"):
            print(f"    {line}")

        if "decoded_output" in fp:
            print(f"\n  EXPECTED OUTPUT (ground truth - NOT sent to LLMs):")
            for line in fp["decoded_output"].split("\n"):
                print(f"    {line}")

    # --- Image context (what gets sent as vision input) ---
    print(f"\n{'=' * 70}")
    print("  RENDERING IMAGES...")
    print(f"{'=' * 70}")

    fig, axes = plt.subplots(total_rows, 3, figsize=(12, 3.5 * total_rows))
    if total_rows == 1:
        axes = [axes]

    for i, pair in enumerate(task["train"]):
        plot_grid_on_ax(axes[i][0], pair["input"], f"Train {i+1} Input")
        plot_grid_on_ax(axes[i][1], pair["output"], f"Train {i+1} Output")
        axes[i][2].axis("off")
        axes[i][2].set_title(f"Train {i+1} (no prediction)", fontsize=9, color="gray")

    for i, pair in enumerate(task["test"]):
        row = n_train + i
        plot_grid_on_ax(axes[row][0], pair["input"], f"Test {i+1} Input")
        plot_grid_on_ax(axes[row][1], pair["output"], f"Test {i+1} Expected (hidden)")
        axes[row][2].axis("off")
        axes[row][2].set_title("(LLMs must predict this)", fontsize=9, color="red")

    fig.suptitle(f"Task: {args.task_id}  —  Full Context Preview", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = args.output or f"results/{args.task_id}_context.png"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n  Image saved to: {out_path}")

    # Also show the base64 size for each grid (what actually goes over the wire)
    print(f"\n{'=' * 70}")
    print("  BASE64 IMAGE SIZES (what gets sent via vision API)")
    print(f"{'=' * 70}")
    for i, pair in enumerate(task["train"]):
        b64_in = render_grid(pair["input"])
        b64_out = render_grid(pair["output"])
        print(f"  Train {i+1} input:  {len(b64_in):,} chars  |  output: {len(b64_out):,} chars")

    for i, pair in enumerate(task["test"]):
        b64_in = render_grid(pair["input"])
        print(f"  Test  {i+1} input:  {len(b64_in):,} chars")

    print(f"\n  Done! Open {out_path} to see the visual context.\n")


if __name__ == "__main__":
    main()
