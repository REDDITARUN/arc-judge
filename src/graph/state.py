"""State schema for the collaborative ARC solver — plain Python, no LangChain."""

from __future__ import annotations

from typing import Any, TypedDict


class Message(TypedDict):
    agent: str
    stage: str
    round: int
    content: str


class Vote(TypedDict):
    stage: str
    round: int
    agent: str
    voted_for: str
    reason: str


class Decision(TypedDict):
    stage: str
    round: int
    winner: str
    vote_tally: dict[str, int]
    summary: str


class TokenUsage(TypedDict):
    agent: str
    stage: str
    round: int
    input_tokens: int
    output_tokens: int
    thinking_tokens: int


class CollabState(TypedDict):
    task_id: str
    task_raw: dict[str, Any]
    train_context: list[dict[str, Any]]
    test_context: dict[str, Any]

    conversation: list[Message]
    vote_history: list[Vote]
    decision_history: list[Decision]
    token_usage: list[TokenUsage]

    stage: str
    round_num: int
    max_rounds: int
    force_vote_after: int

    stage_votes: dict[str, str]
    silent_agents: list[str]

    understanding: str
    checklist: list[str]
    proposed_solutions: dict[str, list[list[int]]]
    final_answer: list[list[int]]

    stage_results: dict[str, dict[str, Any]]


APPEND_KEYS = frozenset({"conversation", "vote_history", "decision_history", "token_usage"})


def apply_updates(state: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Merge updates into state. Keys in APPEND_KEYS extend rather than replace."""
    for key, value in updates.items():
        if key in APPEND_KEYS and isinstance(value, list):
            state[key] = state.get(key, []) + value
        else:
            state[key] = value
    return state
