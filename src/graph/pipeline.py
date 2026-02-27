"""Pipeline: runs all three stages in sequence. Pure Python, no LangGraph."""

from __future__ import annotations

from typing import Any

from rich.console import Console

from src.agents.base import BaseAgent
from src.context.renderer import render_pair
from src.graph.state import apply_updates
from src.graph import understanding as s1
from src.graph import planning as s2
from src.graph import execution as s3
from src.graph.stage_runner import run_stage

console = Console()


def _prepare_context(state: dict[str, Any]) -> dict[str, Any]:
    console.print(f"\n[bold]Preparing context for task {state['task_id']}...[/]")
    task = state["task_raw"]

    train_imgs = [render_pair(p) for p in task["train"]]
    test_imgs = render_pair(task["test"][0]) if task["test"] else {}

    return {
        "train_context": train_imgs,
        "test_context": test_imgs,
        "stage": "understanding",
        "round_num": 1,
        "stage_votes": {},
        "silent_agents": [],
    }


def _transition_to_planning(state: dict[str, Any]) -> dict[str, Any]:
    console.print("\n[bold green]>>> Transitioning to Stage 2: Planning[/]")
    understanding = state.get("understanding", "")
    if not understanding:
        last_msgs = [
            m for m in state["conversation"] if m["stage"] == "understanding"
        ]
        if last_msgs:
            understanding = last_msgs[-1]["content"]

    return {
        "stage": "planning",
        "round_num": 1,
        "stage_votes": {},
        "silent_agents": [],
        "understanding": understanding,
    }


def _transition_to_execution(state: dict[str, Any]) -> dict[str, Any]:
    console.print("\n[bold magenta]>>> Transitioning to Stage 3: Execution[/]")
    return {
        "stage": "execution",
        "round_num": 1,
        "stage_votes": {},
        "silent_agents": [],
        "proposed_solutions": {},
    }


def _finalize(state: dict[str, Any]) -> None:
    answer = state.get("final_answer")
    if answer:
        console.print("\n[bold green]FINAL ANSWER:[/]")
        for row in answer:
            console.print("  " + " ".join(str(c) for c in row))
    else:
        console.print("\n[bold red]NO ANSWER PRODUCED[/]")


def run_pipeline(agents: list[BaseAgent], state: dict[str, Any]) -> dict[str, Any]:
    """Run the full 3-stage collaborative pipeline and return final state."""

    # Prepare context
    state = apply_updates(state, _prepare_context(state))

    # Stage 1: Understanding
    state = run_stage(s1.get_config(), agents, state)

    # Transition to planning
    state = apply_updates(state, _transition_to_planning(state))

    # Stage 2: Planning
    state = run_stage(s2.get_config(), agents, state)

    # Transition to execution
    state = apply_updates(state, _transition_to_execution(state))

    # Stage 3: Execution
    state = run_stage(s3.get_config(), agents, state)

    # Finalize
    _finalize(state)

    return state
