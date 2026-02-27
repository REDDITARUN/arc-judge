"""Evaluate predicted grids and persist results. Local JSON only — no external services."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console

console = Console()

# ---------------------------------------------------------------------------
# Model pricing ($ per million tokens)
# ---------------------------------------------------------------------------

MODEL_PRICING: dict[str, dict[str, float]] = {
    "claude": {"input": 5.0, "output": 25.0, "thinking": 25.0},
    "gemini": {"input": 3.5, "output": 10.5, "thinking": 10.5},
    "gpt": {"input": 5.0, "output": 15.0, "thinking": 15.0},
}


def exact_match(predicted: list[list[int]], expected: list[list[int]]) -> bool:
    if len(predicted) != len(expected):
        return False
    return all(row_p == row_e for row_p, row_e in zip(predicted, expected))


def evaluate_task(
    task_id: str,
    task_data: dict[str, Any],
    predictions: list[list[list[int]]],
) -> dict[str, Any]:
    results: list[dict] = []
    correct = 0

    for i, test_case in enumerate(task_data["test"]):
        expected = test_case["output"]
        predicted = predictions[i] if i < len(predictions) else None

        match = False
        if predicted is not None:
            match = exact_match(predicted, expected)
        if match:
            correct += 1

        results.append({
            "test_index": i,
            "correct": match,
            "predicted_shape": (
                f"{len(predicted)}x{len(predicted[0])}" if predicted else "none"
            ),
            "expected_shape": f"{len(expected)}x{len(expected[0])}",
        })

    total = len(task_data["test"])
    return {
        "task_id": task_id,
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total > 0 else 0.0,
        "test_results": results,
    }


# ---------------------------------------------------------------------------
# Token aggregation
# ---------------------------------------------------------------------------

def aggregate_tokens(
    token_usage: list[dict],
) -> dict[str, dict[str, int]]:
    agg: dict[str, dict[str, int]] = defaultdict(
        lambda: {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}
    )
    for entry in token_usage:
        agent = entry["agent"]
        agg[agent]["input_tokens"] += entry.get("input_tokens", 0)
        agg[agent]["output_tokens"] += entry.get("output_tokens", 0)
        agg[agent]["thinking_tokens"] += entry.get("thinking_tokens", 0)
    return dict(agg)


def compute_cost(agent: str, tokens: dict[str, int]) -> float:
    pricing = MODEL_PRICING.get(agent, {"input": 5.0, "output": 15.0, "thinking": 15.0})
    return (
        tokens["input_tokens"] * pricing["input"] / 1_000_000
        + tokens["output_tokens"] * pricing["output"] / 1_000_000
        + tokens["thinking_tokens"] * pricing["thinking"] / 1_000_000
    )


def total_tokens(tokens: dict[str, int]) -> int:
    return tokens["input_tokens"] + tokens["output_tokens"] + tokens["thinking_tokens"]


# ---------------------------------------------------------------------------
# Metadata builder (for logging to result JSON)
# ---------------------------------------------------------------------------

def build_run_metadata(
    result: dict[str, Any],
    state_snapshot: dict[str, Any],
) -> dict[str, Any]:
    stage_results = state_snapshot.get("stage_results", {})
    token_usage = state_snapshot.get("token_usage", [])
    token_agg = aggregate_tokens(token_usage)

    zero = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}

    def stage_cell(stage_name: str) -> str:
        sr = stage_results.get(stage_name, {})
        if not sr:
            return ""
        return f"{sr.get('winner', '?')} (R{sr.get('rounds_used', '?')})"

    rounds_parts = []
    total_rounds = 0
    for s in ["understanding", "planning", "execution"]:
        sr = stage_results.get(s, {})
        r = sr.get("rounds_used", 0)
        rounds_parts.append(str(r))
        total_rounds += r

    return {
        "task_id": result["task_id"],
        "s1_winner": stage_cell("understanding"),
        "s2_winner": stage_cell("planning"),
        "s3_winner": stage_cell("execution"),
        "rounds_used": "+".join(rounds_parts) + f" = {total_rounds}",
        "total_rounds": total_rounds,
        "result": "PASS" if result.get("accuracy", 0) == 1.0 else "FAIL",
        "claude_tokens": total_tokens(token_agg.get("claude", zero)),
        "gemini_tokens": total_tokens(token_agg.get("gemini", zero)),
        "gpt_tokens": total_tokens(token_agg.get("gpt", zero)),
        "total_tokens": sum(total_tokens(t) for t in token_agg.values()),
        "claude_cost": round(compute_cost("claude", token_agg.get("claude", zero)), 4),
        "gemini_cost": round(compute_cost("gemini", token_agg.get("gemini", zero)), 4),
        "gpt_cost": round(compute_cost("gpt", token_agg.get("gpt", zero)), 4),
        "total_cost": round(sum(compute_cost(a, t) for a, t in token_agg.items()), 4),
    }


# ---------------------------------------------------------------------------
# Result persistence (local JSON)
# ---------------------------------------------------------------------------

def save_result(
    result: dict[str, Any],
    state_snapshot: dict[str, Any],
    output_dir: str | Path = "results",
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{result['task_id']}_{timestamp}.json"
    path = output_dir / filename

    token_agg = aggregate_tokens(state_snapshot.get("token_usage", []))
    total_cost = sum(compute_cost(a, t) for a, t in token_agg.items())

    metadata = build_run_metadata(result, state_snapshot)

    payload = {
        "result": result,
        "metadata": metadata,
        "stage_results": state_snapshot.get("stage_results", {}),
        "token_usage_summary": {
            agent: {**tokens, "total": total_tokens(tokens), "cost_usd": round(compute_cost(agent, tokens), 4)}
            for agent, tokens in token_agg.items()
        },
        "total_cost_usd": round(total_cost, 4),
        "conversation": state_snapshot.get("conversation", []),
        "vote_history": state_snapshot.get("vote_history", []),
        "decision_history": state_snapshot.get("decision_history", []),
        "understanding": state_snapshot.get("understanding", ""),
        "checklist": state_snapshot.get("checklist", []),
        "final_answer": state_snapshot.get("final_answer", []),
        "timestamp": timestamp,
    }

    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    console.print(f"  Result saved to [cyan]{path}[/]")
    return path
