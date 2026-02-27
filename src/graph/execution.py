"""Stage 3: Solution Execution — config for the generic stage runner."""

from __future__ import annotations

import re
from typing import Any

from src.graph.stage_runner import StageConfig, detect_inline_vote
from src.graph.state import CollabState
from src.prompts import (
    COLLAB_PREAMBLE,
    EXECUTION_DISCUSS,
    EXECUTION_FORCE_VOTE,
    PERSONAS,
    format_conversation_history,
    format_images_for_message,
    format_task_context,
    format_vote_status,
)
from src.voting import find_grid_consensus


def build_messages(state: CollabState, agent_name: str) -> tuple[str, list[dict]]:
    system = f"{PERSONAS[agent_name]}\n\n{COLLAB_PREAMBLE}"

    history = format_conversation_history(
        state["conversation"], state["vote_history"], state["decision_history"]
    )
    text_context = format_task_context(state, include_test=True)
    image_parts = format_images_for_message(state, include_test=True)

    checklist = state.get("checklist", [])
    checklist_str = "\n".join(
        f"{i+1}. {s}" for i, s in enumerate(checklist)
    ) if checklist else "No formal checklist — use the agreed interpretation."

    vote_status = format_vote_status(
        state.get("stage_votes", {}), state.get("silent_agents", [])
    )
    stage_prompt = EXECUTION_DISCUSS.format(
        round=state["round_num"],
        max_rounds=state["max_rounds"],
        understanding=state.get("understanding", "No consensus."),
        checklist=checklist_str,
        vote_status=vote_status,
    )

    content_parts: list[dict] = []
    content_parts.extend(image_parts)
    content_parts.append({"type": "text", "text": text_context})
    if history:
        content_parts.append(
            {"type": "text", "text": f"\n=== FULL CONVERSATION HISTORY ===\n{history}\n"}
        )
    content_parts.append({"type": "text", "text": stage_prompt})

    return system, content_parts


def build_vote_messages(state: CollabState, agent_name: str) -> tuple[str, str]:
    system = f"{PERSONAS[agent_name]}\n\n{COLLAB_PREAMBLE}"

    history = format_conversation_history(
        state["conversation"], state["vote_history"], state["decision_history"]
    )

    solutions_text = ""
    for name, grid in state.get("proposed_solutions", {}).items():
        grid_str = "\n".join(" ".join(str(c) for c in row) for row in grid)
        solutions_text += f"\n[{name.upper()}]'s proposed grid:\n{grid_str}\n"

    content = f"{history}\n\n{solutions_text}\n\n{EXECUTION_FORCE_VOTE}"
    return system, content


def _parse_grid(text: str) -> list[list[int]] | None:
    m = re.search(r"```grid\s*\n([\s\S]*?)```", text)
    if not m:
        m = re.search(r"```\s*\n([\s\S]*?)```", text)
    if not m:
        return None

    raw = m.group(1).strip()
    grid: list[list[int]] = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        nums = re.findall(r"\d+", line)
        if nums:
            grid.append([int(n) for n in nums])

    return grid if grid else None


def parse_stage_output(winner_content: str, state: CollabState) -> dict[str, Any]:
    solutions = state.get("proposed_solutions", {})
    if solutions:
        consensus_agent = find_grid_consensus(solutions)
        if consensus_agent:
            return {"final_answer": solutions[consensus_agent]}

    grid = _parse_grid(winner_content)
    if grid:
        return {"final_answer": grid}

    stage_votes = state.get("stage_votes", {})
    for agent_name, target in stage_votes.items():
        if target in solutions:
            return {"final_answer": solutions[target]}

    if solutions:
        return {"final_answer": list(solutions.values())[0]}

    return {"final_answer": []}


def on_agent_response(
    agent_name: str, text: str, current_updates: dict
) -> dict[str, Any]:
    grid = _parse_grid(text)
    if grid:
        solutions = dict(current_updates.get("proposed_solutions", {}))
        solutions[agent_name] = grid
        return {"proposed_solutions": solutions}
    return {}


def get_config() -> StageConfig:
    return StageConfig(
        name="execution",
        build_messages=build_messages,
        build_vote_messages=build_vote_messages,
        parse_inline_vote=detect_inline_vote,
        parse_stage_output=parse_stage_output,
        on_agent_response=on_agent_response,
        color="magenta",
    )
