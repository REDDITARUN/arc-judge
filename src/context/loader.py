"""Load ARC-AGI task JSON files from both v1 and v2 datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_task(task_path: str | Path) -> dict[str, Any]:
    """Load a single ARC task from its JSON file.

    Returns dict with 'train' and 'test' lists of {input, output} pairs.
    """
    path = Path(task_path)
    if not path.exists():
        raise FileNotFoundError(f"Task file not found: {path}")
    with open(path) as f:
        return json.load(f)


def get_task_path(task_id: str, data_dir: str | Path) -> Path:
    """Resolve a task ID to its JSON path, searching training/ then evaluation/."""
    data_dir = Path(data_dir)
    for subset in ("training", "evaluation"):
        path = data_dir / subset / f"{task_id}.json"
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Task {task_id} not found in {data_dir}/training or {data_dir}/evaluation"
    )


def list_tasks(data_dir: str | Path, subset: str = "evaluation") -> list[str]:
    """List all task IDs in a given subset (training or evaluation)."""
    data_dir = Path(data_dir)
    subset_dir = data_dir / subset
    if not subset_dir.exists():
        raise FileNotFoundError(f"Subset directory not found: {subset_dir}")
    return sorted(p.stem for p in subset_dir.glob("*.json"))
