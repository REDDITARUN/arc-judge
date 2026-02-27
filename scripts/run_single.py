#!/usr/bin/env python3
"""Quick script to solve a single ARC task.

Usage:
    python -m scripts.run_single <task_id> [--config config.yaml]

Example:
    python -m scripts.run_single 00576224
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.main import run_single

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("task_id", help="ARC task ID")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    run_single(args.task_id, args.config)
