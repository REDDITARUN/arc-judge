"""Stage 2: Solution Planning — config for the generic stage runner."""

from __future__ import annotations

import re
from typing import Any

from src.graph.stage_runner import StageConfig, detect_inline_vote
from src.graph.state import CollabState
from src.prompts import (
    COLLAB_PREAMBLE,
    PERSONAS,
    PLANNING_DISCUSS,
    PLANNING_FORCE_VOTE,
    format_conversation_history,
    format_images_for_message,
    format_task_context,
    format_vote_status,
)


def build_messages(state: CollabState, agent_name: str) -> tuple[str, list[dict]]:
    system = f"{PERSONAS[agent_name]}\n\n{COLLAB_PREAMBLE}"

    history = format_conversation_history(
        state["conversation"], state["vote_history"], state["decision_history"]
    )
    text_context = format_task_context(state, include_test=True)
    image_parts = format_images_for_message(state, include_test=True)

    vote_status = format_vote_status(
        state.get("stage_votes", {}), state.get("silent_agents", [])
    )
    stage_prompt = PLANNING_DISCUSS.format(
        round=state["round_num"],
        max_rounds=state["max_rounds"],
        understanding=state.get("understanding", "No consensus reached."),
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
    content = f"{history}\n\n{PLANNING_FORCE_VOTE}"
    return system, content


def parse_stage_output(winner_content: str, state: CollabState) -> dict[str, Any]:
    checklist: list[str] = []

    m = re.search(r"CHECKLIST:\s*\n((?:\d+\..+\n?)+)", winner_content, re.IGNORECASE)
    if m:
        raw = m.group(1).strip()
        for line in raw.split("\n"):
            line = re.sub(r"^\d+\.\s*", "", line.strip())
            if line:
                checklist.append(line)
    else:
        for line in winner_content.split("\n"):
            m = re.match(r"^\s*\d+\.\s+(.+)", line)
            if m:
                checklist.append(m.group(1).strip())

    if not checklist:
        checklist = ["Follow the agreed interpretation to produce output"]

    return {"checklist": checklist}


def get_config() -> StageConfig:
    return StageConfig(
        name="planning",
        build_messages=build_messages,
        build_vote_messages=build_vote_messages,
        parse_inline_vote=detect_inline_vote,
        parse_stage_output=parse_stage_output,
        color="green",
    )
