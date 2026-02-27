"""Decode ARC grid integers to human-readable color name strings."""

from __future__ import annotations

COLOR_MAP: dict[int, str] = {
    0: "black",
    1: "blue",
    2: "red",
    3: "green",
    4: "yellow",
    5: "gray",
    6: "magenta",
    7: "orange",
    8: "cyan",
    9: "maroon",
}


def decode_grid(grid: list[list[int]]) -> str:
    """Convert a 2D integer grid to a color-name string representation.

    Example: [[0, 1], [2, 3]] ->
        "black blue\\n red green"
    """
    rows: list[str] = []
    for row in grid:
        rows.append(" ".join(COLOR_MAP.get(cell, f"?{cell}") for cell in row))
    return "\n".join(rows)


def encode_grid(grid: list[list[int]]) -> str:
    """Format a 2D integer grid as a string (the raw numeric encoding)."""
    return "\n".join(" ".join(str(cell) for cell in row) for row in grid)


def format_pair(
    pair: dict, pair_idx: int, label: str = "Example"
) -> dict[str, str]:
    """Format a single input/output pair in both decoded and encoded forms.

    Returns dict with keys: decoded_input, decoded_output, encoded_input, encoded_output.
    """
    result: dict[str, str] = {}
    result["label"] = f"{label} {pair_idx + 1}"
    result["decoded_input"] = decode_grid(pair["input"])
    result["encoded_input"] = encode_grid(pair["input"])

    if "output" in pair:
        result["decoded_output"] = decode_grid(pair["output"])
        result["encoded_output"] = encode_grid(pair["output"])

    return result
