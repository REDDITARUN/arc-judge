"""Voting logic: tallying, consensus detection, and tie-breaking."""

from __future__ import annotations

from collections import Counter
from typing import Any

from src.graph.state import Decision, Vote


def tally_votes(votes: dict[str, str]) -> dict[str, int]:
    """Count how many votes each target received."""
    return dict(Counter(votes.values()))


def find_winner(votes: dict[str, str], threshold: int = 2) -> str | None:
    """Return the winner if any target meets the threshold, else None."""
    tally = tally_votes(votes)
    for target, count in tally.items():
        if count >= threshold:
            return target
    return None


def is_unanimous(votes: dict[str, str]) -> bool:
    """Check if all agents voted for the same target."""
    values = list(votes.values())
    return len(set(values)) == 1 and len(values) > 0


def grids_match(grid_a: list[list[int]], grid_b: list[list[int]]) -> bool:
    """Check exact equality of two 2D grids."""
    if len(grid_a) != len(grid_b):
        return False
    return all(row_a == row_b for row_a, row_b in zip(grid_a, grid_b))


def find_grid_consensus(
    solutions: dict[str, list[list[int]]],
) -> str | None:
    """If 2+ agents produced identical grids, return one of their names."""
    agents = list(solutions.keys())
    for i, a in enumerate(agents):
        for b in agents[i + 1 :]:
            if grids_match(solutions[a], solutions[b]):
                return a
    return None


def build_vote_records(
    votes: dict[str, str],
    reasons: dict[str, str],
    stage: str,
    round_num: int,
) -> list[Vote]:
    """Create Vote entries for the vote_history."""
    return [
        Vote(
            stage=stage,
            round=round_num,
            agent=agent,
            voted_for=target,
            reason=reasons.get(agent, ""),
        )
        for agent, target in votes.items()
    ]


def build_decision(
    votes: dict[str, str],
    winner: str,
    summary: str,
    stage: str,
    round_num: int,
) -> Decision:
    """Create a Decision entry for the decision_history."""
    return Decision(
        stage=stage,
        round=round_num,
        winner=winner,
        vote_tally=tally_votes(votes),
        summary=summary,
    )


def format_vote_result(
    votes: dict[str, str],
    reasons: dict[str, str],
    winner: str | None,
) -> str:
    """Format a human-readable summary of a vote round."""
    lines = ["=== VOTE RESULTS ==="]
    for agent, target in sorted(votes.items()):
        reason = reasons.get(agent, "")
        lines.append(f"  {agent} voted for: {target}")
        if reason:
            lines.append(f"    reason: {reason}")
    if winner:
        tally = tally_votes(votes)
        lines.append(f"  WINNER: {winner} (votes: {tally})")
    else:
        lines.append("  NO CONSENSUS — continuing discussion")
    lines.append("====================")
    return "\n".join(lines)
