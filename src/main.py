"""CLI entry point for the ARC-AGI collaborative multi-LLM solver."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import yaml
from dotenv import load_dotenv
from rich.console import Console

from src.agents.claude_agent import ClaudeAgent
from src.agents.gemini_agent import GeminiAgent
from src.agents.gpt_agent import GPTAgent
from src.context.loader import get_task_path, list_tasks, load_task
from src.evaluator import build_run_metadata, evaluate_task, save_result
from src.graph.pipeline import run_pipeline

console = Console()


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def create_agents(config: dict[str, Any]) -> list:
    models_cfg = config.get("models", {})
    shared_max_tokens = models_cfg.get("max_tokens", 16000)

    claude_cfg = {"max_tokens": shared_max_tokens, **models_cfg.get("claude", {})}
    gemini_cfg = {"max_tokens": shared_max_tokens, **models_cfg.get("gemini", {})}
    gpt_cfg = {"max_tokens": shared_max_tokens, **models_cfg.get("gpt", {})}

    return [
        ClaudeAgent.from_config(claude_cfg),
        GeminiAgent.from_config(gemini_cfg),
        GPTAgent.from_config(gpt_cfg),
    ]


def solve_task(
    task_id: str,
    config: dict[str, Any],
    agents: list,
) -> dict[str, Any]:
    data_path = config["dataset"]["data_path"]
    task_path = get_task_path(task_id, data_path)
    task_data = load_task(task_path)

    max_rounds = config["stages"]["understanding"]["max_rounds"]
    force_vote_after = config["stages"].get("force_vote_after", 5)

    initial_state: dict[str, Any] = {
        "task_id": task_id,
        "task_raw": task_data,
        "train_context": [],
        "test_context": {},
        "conversation": [],
        "vote_history": [],
        "decision_history": [],
        "token_usage": [],
        "stage": "understanding",
        "round_num": 1,
        "max_rounds": max_rounds,
        "force_vote_after": force_vote_after,
        "stage_votes": {},
        "silent_agents": [],
        "understanding": "",
        "checklist": [],
        "proposed_solutions": {},
        "final_answer": [],
        "stage_results": {},
    }

    console.print(f"\n[bold]{'='*60}[/]")
    console.print(f"[bold]Solving task: {task_id}[/]")
    console.print(f"[bold]{'='*60}[/]")

    return run_pipeline(agents, initial_state)


def _finalize_task(
    task_id: str,
    config: dict[str, Any],
    final_state: dict[str, Any],
) -> None:
    data_path = config["dataset"]["data_path"]
    task_path = get_task_path(task_id, data_path)
    task_data = load_task(task_path)

    prediction = final_state.get("final_answer", [])
    result = evaluate_task(task_id, task_data, [prediction])
    save_result(result, final_state)

    metadata = build_run_metadata(result, final_state)
    console.print(
        f"  [bold]{'PASS' if metadata['result'] == 'PASS' else 'FAIL'}[/] "
        f"| Rounds: {metadata['rounds_used']} "
        f"| Cost: ${metadata['total_cost']}"
    )


def _run_one_task(
    task_id: str,
    config: dict[str, Any],
    worker_id: int,
) -> str:
    """Self-contained worker: creates its own agents, solves one task."""
    agents = create_agents(config)
    try:
        final_state = solve_task(task_id, config, agents)
        _finalize_task(task_id, config, final_state)
        return f"{task_id}: OK"
    except Exception as e:
        console.print(f"[red]ERROR on {task_id} (worker {worker_id}): {e}[/]")
        return f"{task_id}: ERROR — {e}"


def run_single(task_id: str, config_path: str = "config.yaml") -> None:
    load_dotenv()
    config = load_config(config_path)
    agents = create_agents(config)

    final_state = solve_task(task_id, config, agents)
    _finalize_task(task_id, config, final_state)


def run_batch(
    task_ids: list[str] | None = None,
    subset: str = "evaluation",
    config_path: str = "config.yaml",
    limit: int | None = None,
    workers: int = 1,
) -> None:
    load_dotenv()
    config = load_config(config_path)

    data_path = config["dataset"]["data_path"]
    if task_ids is None:
        task_ids = list_tasks(data_path, subset)

    if limit:
        task_ids = task_ids[:limit]

    total = len(task_ids)
    console.print(
        f"\n[bold]Running batch evaluation: "
        f"{total} tasks, {workers} worker(s)[/]"
    )

    if workers <= 1:
        agents = create_agents(config)
        for i, task_id in enumerate(task_ids):
            console.print(f"\n[dim]Task {i+1}/{total}[/]")
            try:
                final_state = solve_task(task_id, config, agents)
                _finalize_task(task_id, config, final_state)
            except Exception as e:
                console.print(f"[red]ERROR on {task_id}: {e}[/]")
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_run_one_task, tid, config, i % workers): tid
                for i, tid in enumerate(task_ids)
            }
            for future in as_completed(futures):
                tid = futures[future]
                completed += 1
                try:
                    result_msg = future.result()
                    console.print(
                        f"  [dim][{completed}/{total}][/] {result_msg}"
                    )
                except Exception as e:
                    console.print(
                        f"  [red][{completed}/{total}] {tid}: CRASH — {e}[/]"
                    )

    console.print(f"\n[bold green]Batch complete. {total} tasks processed.[/]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ARC-AGI Collaborative Multi-LLM Solver"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    single_parser = sub.add_parser("solve", help="Solve a single task")
    single_parser.add_argument("task_id", help="ARC task ID (hex string)")
    single_parser.add_argument(
        "--config", default="config.yaml", help="Path to config file"
    )

    batch_parser = sub.add_parser("batch", help="Run batch evaluation")
    batch_parser.add_argument(
        "--config", default="config.yaml", help="Path to config file"
    )
    batch_parser.add_argument(
        "--subset",
        default="evaluation",
        choices=["training", "evaluation"],
        help="Which subset to evaluate",
    )
    batch_parser.add_argument(
        "--limit", type=int, default=None, help="Max number of tasks"
    )
    batch_parser.add_argument(
        "--tasks", nargs="+", default=None, help="Specific task IDs"
    )
    batch_parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of concurrent task workers (default: 1)",
    )

    args = parser.parse_args()

    if args.command == "solve":
        run_single(args.task_id, args.config)
    elif args.command == "batch":
        run_batch(args.tasks, args.subset, args.config, args.limit, args.workers)


if __name__ == "__main__":
    main()
