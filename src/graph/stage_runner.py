"""Generic stage runner: parallel R1, sequential R2+, inline voting, consensus.

Pure Python — no LangChain, no LangGraph. Each stage supplies its own prompt
builder and response parser via a StageConfig.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable

from rich.console import Console

from src.agents.base import BaseAgent, InvokeResult
from src.graph.state import (
    CollabState,
    Decision,
    Message,
    TokenUsage,
    Vote,
    apply_updates,
)
from src.voting import (
    find_winner,
    format_vote_result,
    tally_votes,
)

console = Console()


@dataclass
class StageConfig:
    name: str
    build_messages: Callable[..., tuple[str, Any]]
    build_vote_messages: Callable[..., tuple[str, Any]]
    parse_inline_vote: Callable[[str], tuple[str, str]]
    parse_stage_output: Callable[[str, CollabState], dict[str, Any]]
    on_agent_response: Callable[[str, str, dict], dict] | None = None
    color: str = "cyan"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def detect_inline_vote(text: str) -> tuple[str, str]:
    m = re.search(r"VOTE_FOR:\s*(\w+)", text, re.IGNORECASE)
    if m:
        voted_for = m.group(1).lower()
        reason_m = re.search(r"REASON:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
        reason = reason_m.group(1).strip() if reason_m else ""
        return voted_for, reason
    return "", ""


def _record_token_usage(
    agent_name: str, stage: str, round_num: int, result: InvokeResult
) -> TokenUsage:
    return TokenUsage(
        agent=agent_name,
        stage=stage,
        round=round_num,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        thinking_tokens=result.thinking_tokens,
    )


def _check_consensus(stage_votes: dict[str, str], threshold: int = 2) -> str | None:
    return find_winner(stage_votes, threshold)


# ---------------------------------------------------------------------------
# Core stage operations
# ---------------------------------------------------------------------------

def _run_round(
    cfg: StageConfig, agents: list[BaseAgent], state: dict[str, Any]
) -> dict[str, Any]:
    """Execute one round of discussion and return state updates."""
    round_num = state["round_num"]
    stage = cfg.name
    silent = set(state.get("silent_agents", []))
    stage_votes = dict(state.get("stage_votes", {}))

    new_messages: list[Message] = []
    new_token_usage: list[TokenUsage] = []
    new_vote_history: list[Vote] = []
    extra_updates: dict[str, Any] = {}

    active_agents = [a for a in agents if a.name not in silent]
    if not active_agents:
        return {"round_num": round_num + 1}

    def _invoke(agent: BaseAgent) -> tuple[str, InvokeResult]:
        system, content = cfg.build_messages(state, agent.name)
        result = agent.invoke(system, content)
        return agent.name, result

    def _process(agent_name: str, result: InvokeResult):
        console.print(f"  [{agent_name}] {result.text[:200]}...")

        new_messages.append(Message(
            agent=agent_name, stage=stage,
            round=round_num, content=result.text,
        ))
        new_token_usage.append(
            _record_token_usage(agent_name, stage, round_num, result)
        )

        if cfg.on_agent_response:
            extras = cfg.on_agent_response(agent_name, result.text, extra_updates)
            if extras:
                extra_updates.update(extras)

        voted_for, reason = detect_inline_vote(result.text)
        if voted_for and voted_for != agent_name:
            stage_votes[agent_name] = voted_for
            silent.add(agent_name)
            new_vote_history.append(Vote(
                stage=stage, round=round_num,
                agent=agent_name, voted_for=voted_for, reason=reason,
            ))
            console.print(f"  [yellow]{agent_name} voted for {voted_for}[/]")

    if round_num == 1:
        console.print(
            f"  [bold {cfg.color}][{stage.upper()} R{round_num}][/] "
            f"All agents thinking in parallel..."
        )
        results: dict[str, InvokeResult] = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(_invoke, a): a.name for a in active_agents
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    _, result = future.result()
                    results[name] = result
                    console.print(f"  [green]{name} responded[/]")
                except Exception as exc:
                    console.print(
                        f"  [red]{name} failed: {type(exc).__name__}: {exc}[/]"
                    )

        for agent in agents:
            if agent.name in results:
                _process(agent.name, results[agent.name])
    else:
        for agent in active_agents:
            console.print(
                f"  [bold {cfg.color}][{stage.upper()} R{round_num}][/] "
                f"{agent.name} is thinking..."
            )
            try:
                _, result = _invoke(agent)
            except Exception as exc:
                console.print(
                    f"  [red]{agent.name} failed: {type(exc).__name__}: {exc}[/]"
                )
                continue

            _process(agent.name, result)

            winner = _check_consensus(stage_votes)
            if winner:
                console.print(
                    f"  [bold green]Consensus reached mid-round! "
                    f"Winner: {winner}[/]"
                )
                break

    updates: dict[str, Any] = {
        "conversation": new_messages,
        "token_usage": new_token_usage,
        "vote_history": new_vote_history,
        "stage_votes": stage_votes,
        "silent_agents": list(silent),
        "round_num": round_num + 1,
    }
    updates.update(extra_updates)
    return updates


def _check_progress(
    cfg: StageConfig, agents: list[BaseAgent], state: dict[str, Any]
) -> str:
    """Decide next action: continue / force_vote / revote / done."""
    stage_votes = state.get("stage_votes", {})
    round_num = state["round_num"]
    max_rounds = state["max_rounds"]
    force_after = state.get("force_vote_after", 5)

    if _check_consensus(stage_votes):
        return "done"

    if len(stage_votes) == len(agents):
        return "revote"

    if round_num > max_rounds or round_num > force_after:
        return "force_vote"

    return "continue"


def _run_force_vote(
    cfg: StageConfig, agents: list[BaseAgent], state: dict[str, Any]
) -> dict[str, Any]:
    """Force all non-voted agents to cast a vote."""
    stage = cfg.name
    stage_votes = dict(state.get("stage_votes", {}))
    silent = set(state.get("silent_agents", []))
    round_num = state["round_num"]

    non_voted = [a for a in agents if a.name not in stage_votes]
    if not non_voted:
        return {}

    console.print(
        f"  [bold red][{stage.upper()} R{round_num}][/] "
        f"Forcing vote from: {[a.name for a in non_voted]}"
    )

    new_messages: list[Message] = []
    new_vote_history: list[Vote] = []
    new_token_usage: list[TokenUsage] = []

    for agent in non_voted:
        system, content = cfg.build_vote_messages(state, agent.name)
        result = agent.invoke(system, content)
        text = result.text

        voted_for, reason = detect_inline_vote(text)
        if not voted_for or voted_for == agent.name:
            if stage_votes:
                tally = tally_votes(stage_votes)
                voted_for = max(tally, key=tally.get)
            else:
                others = [a.name for a in agents if a.name != agent.name]
                voted_for = others[0]
            reason = reason or "forced vote"

        stage_votes[agent.name] = voted_for
        silent.add(agent.name)

        new_messages.append(Message(
            agent=agent.name, stage=stage,
            round=round_num, content=f"[FORCED VOTE] {text}",
        ))
        new_vote_history.append(Vote(
            stage=stage, round=round_num,
            agent=agent.name, voted_for=voted_for, reason=reason,
        ))
        new_token_usage.append(
            _record_token_usage(agent.name, stage, round_num, result)
        )

        console.print(f"  [yellow]{agent.name} forced vote: {voted_for}[/]")

    winner = _check_consensus(stage_votes)
    vote_text = format_vote_result(
        stage_votes, {a: "" for a in stage_votes}, winner
    )
    console.print(vote_text)

    return {
        "conversation": new_messages,
        "token_usage": new_token_usage,
        "vote_history": new_vote_history,
        "stage_votes": stage_votes,
        "silent_agents": list(silent),
    }


def _run_revote(
    cfg: StageConfig, agents: list[BaseAgent], state: dict[str, Any]
) -> dict[str, Any]:
    """Handle 3-way split with a revote."""
    stage = cfg.name
    round_num = state["round_num"]

    console.print(
        f"  [bold red][{stage.upper()}][/] 3-way split! Running revote..."
    )

    stage_votes: dict[str, str] = {}
    new_messages: list[Message] = []
    new_vote_history: list[Vote] = []
    new_token_usage: list[TokenUsage] = []

    for agent in agents:
        system, content = cfg.build_vote_messages(state, agent.name)
        result = agent.invoke(system, content)

        voted_for, reason = detect_inline_vote(result.text)
        if not voted_for or voted_for == agent.name:
            others = [a.name for a in agents if a.name != agent.name]
            voted_for = others[0]

        stage_votes[agent.name] = voted_for

        new_messages.append(Message(
            agent=agent.name, stage=stage,
            round=round_num, content=f"[REVOTE] {result.text}",
        ))
        new_vote_history.append(Vote(
            stage=stage, round=round_num,
            agent=agent.name, voted_for=voted_for, reason=reason,
        ))
        new_token_usage.append(
            _record_token_usage(agent.name, stage, round_num, result)
        )

    winner = _check_consensus(stage_votes)
    if not winner:
        winner = list(stage_votes.values())[0]

    vote_text = format_vote_result(
        stage_votes, {a: "" for a in stage_votes}, winner
    )
    console.print(vote_text)

    return {
        "conversation": new_messages,
        "token_usage": new_token_usage,
        "vote_history": new_vote_history,
        "stage_votes": stage_votes,
        "silent_agents": [a.name for a in agents],
    }


def _finalize_stage(
    cfg: StageConfig, agents: list[BaseAgent], state: dict[str, Any]
) -> dict[str, Any]:
    """Record winner and extract structured stage output."""
    stage = cfg.name
    stage_votes = state.get("stage_votes", {})
    round_num = state["round_num"]

    winner = _check_consensus(stage_votes)
    if not winner and stage_votes:
        tally = tally_votes(stage_votes)
        winner = max(tally, key=tally.get)

    console.print(
        f"  [bold green][{stage.upper()}][/] "
        f"Stage complete! Winner: {winner} (R{round_num - 1})"
    )

    winner_content = ""
    for msg in reversed(state["conversation"]):
        if msg["agent"] == winner and msg["stage"] == stage:
            winner_content = msg["content"]
            break

    decision = Decision(
        stage=stage,
        round=round_num - 1,
        winner=winner or "none",
        vote_tally=tally_votes(stage_votes),
        summary=winner_content[:500],
    )

    stage_output = cfg.parse_stage_output(winner_content, state)

    stage_results = dict(state.get("stage_results", {}))
    stage_results[stage] = {
        "winner": winner,
        "rounds_used": round_num - 1,
    }

    updates: dict[str, Any] = {
        "decision_history": [decision],
        "stage_results": stage_results,
    }
    updates.update(stage_output)
    return updates


# ---------------------------------------------------------------------------
# Public: run a full stage loop
# ---------------------------------------------------------------------------

def run_stage(
    cfg: StageConfig, agents: list[BaseAgent], state: dict[str, Any]
) -> dict[str, Any]:
    """Run a complete stage (understanding / planning / execution).

    Loops through rounds, checks progress, handles force-votes and revotes,
    then finalizes. Returns the updated state.
    """
    while True:
        updates = _run_round(cfg, agents, state)
        state = apply_updates(state, updates)

        action = _check_progress(cfg, agents, state)

        if action == "done":
            updates = _finalize_stage(cfg, agents, state)
            state = apply_updates(state, updates)
            break

        elif action == "force_vote":
            updates = _run_force_vote(cfg, agents, state)
            state = apply_updates(state, updates)

            # Re-check after forced votes
            action = _check_progress(cfg, agents, state)
            if action == "revote":
                updates = _run_revote(cfg, agents, state)
                state = apply_updates(state, updates)

            updates = _finalize_stage(cfg, agents, state)
            state = apply_updates(state, updates)
            break

        elif action == "revote":
            updates = _run_revote(cfg, agents, state)
            state = apply_updates(state, updates)

            updates = _finalize_stage(cfg, agents, state)
            state = apply_updates(state, updates)
            break

        # "continue" -> next round

    return state
