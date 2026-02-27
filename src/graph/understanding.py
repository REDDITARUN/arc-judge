"""Stage 1: Problem Understanding — config for the generic stage runner."""

from __future__ import annotations

import re
from typing import Any

from src.graph.stage_runner import StageConfig, detect_inline_vote
from src.graph.state import CollabState
from src.prompts import (
    COLLAB_PREAMBLE,
    PERSONAS,
    UNDERSTANDING_DISCUSS,
    UNDERSTANDING_FORCE_VOTE,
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
    text_context = format_task_context(state, include_test=False)
    image_parts = format_images_for_message(state, include_test=False)

    vote_status = format_vote_status(
        state.get("stage_votes", {}), state.get("silent_agents", [])
    )
    stage_prompt = UNDERSTANDING_DISCUSS.format(
        round=state["round_num"],
        max_rounds=state["max_rounds"],
        vote_status=vote_status,
    )

    content_parts: list[dict] = []
    content_parts.extend(image_parts)
    content_parts.append({"type": "text", "text": text_context})
    if history:
        content_parts.append(
            {"type": "text", "text": f"\n=== CONVERSATION SO FAR ===\n{history}\n"}
        )
    content_parts.append({"type": "text", "text": stage_prompt})

    return system, content_parts


def build_vote_messages(state: CollabState, agent_name: str) -> tuple[str, str]:
    system = f"{PERSONAS[agent_name]}\n\n{COLLAB_PREAMBLE}"

    history = format_conversation_history(
        state["conversation"], state["vote_history"], state["decision_history"]
    )
    content = f"{history}\n\n{UNDERSTANDING_FORCE_VOTE}"
    return system, content


def parse_stage_output(winner_content: str, state: CollabState) -> dict[str, Any]:
    m = re.search(r"SUMMARY:\s*(.+)", winner_content, re.IGNORECASE | re.DOTALL)
    if m:
        return {"understanding": m.group(1).strip()[:2000]}
    return {"understanding": winner_content[:2000]}


def get_config() -> StageConfig:
    return StageConfig(
        name="understanding",
        build_messages=build_messages,
        build_vote_messages=build_vote_messages,
        parse_inline_vote=detect_inline_vote,
        parse_stage_output=parse_stage_output,
        color="cyan",
    )
