#!/usr/bin/env python3
"""Run batch evaluation on ARC-AGI tasks.

Usage:
    python -m scripts.run_batch [--subset evaluation] [--limit 5] [--config config.yaml]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.main import run_batch

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="evaluation", choices=["training", "evaluation"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    run_batch(args.tasks, args.subset, args.config, args.limit)
