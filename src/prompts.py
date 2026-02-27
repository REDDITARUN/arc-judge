"""Centralized prompt templates for every agent persona and pipeline stage."""

from __future__ import annotations

from typing import Any

from src.context.decoder import decode_grid, encode_grid, format_pair
from src.graph.state import CollabState, Decision, Message, Vote

# ---------------------------------------------------------------------------
# Agent personas
# ---------------------------------------------------------------------------

PERSONAS: dict[str, str] = {
    "claude": (
        "You are Claude, a meticulous pattern analyst. "
        "You excel at finding symmetry, geometric transformations, rotations, "
        "reflections, and structural rules in visual grids. You are precise with "
        "spatial relationships and always verify your reasoning against every "
        "example pair before committing to an interpretation."
    ),
    "gemini": (
        "You are Gemini, a creative visual thinker. "
        "You focus on color relationships, object boundaries, figure-ground "
        "separation, and spatial reasoning. You think in terms of objects, shapes, "
        "and their movements across the grid. You often notice things the others miss "
        "by looking at the problem from unconventional angles."
    ),
    "gpt": (
        "You are GPT, a systematic logical reasoner. "
        "You focus on extracting explicit rules, handling edge cases, and "
        "compositional transformations. You break problems into atomic operations "
        "and verify each step. You are the most methodical member of the team and "
        "often catch errors in others' reasoning."
    ),
}

# ---------------------------------------------------------------------------
# Collaboration preamble (shared across all stages)
# ---------------------------------------------------------------------------

COLLAB_PREAMBLE = """\
You are one of three AI collaborators (Claude, Gemini, GPT) working together in a \
room to solve an ARC-AGI puzzle. You can see what the others have said and must \
build on their reasoning. Be specific, cite grid coordinates (row, col) when \
referring to cells, and always explain *why* you believe something.

RULES:
- Be concise but precise. Avoid restating what others already said unless you disagree.
- If you disagree with a colleague, explain exactly where and why.
- When you agree, say so briefly and add any new observations.
- Always reference specific cells, colors, or patterns to support your claims.

VOTING RULES:
- At any point during discussion, if you are confident an interpretation/plan is \
  correct, you may cast a vote by including VOTE_FOR: <agent_name> and \
  REASON: <why> in your response.
- Once you vote, you will sit silent for remaining rounds — so only vote when sure.
- You CANNOT vote for yourself.
- If 2 out of 3 agents vote for the same target, that becomes the consensus.
- After several rounds of discussion, a forced vote may be triggered.
"""

# ---------------------------------------------------------------------------
# Stage 1 – Understanding
# ---------------------------------------------------------------------------

UNDERSTANDING_DISCUSS = """\
=== STAGE 1: PROBLEM UNDERSTANDING (Round {round}/{max_rounds}) ===

Study the example input→output pairs below in all three formats (image, color-name \
decoded, and numeric encoded). Your goal is to figure out the TRANSFORMATION RULE \
that converts each input into its output.

Think about:
- What objects/patterns exist in the input?
- How do they change in the output?
- Are there color substitutions, spatial moves, reflections, rotations, tiling, \
  scaling, fills, or conditional rules?
- Does the output grid change size? If so, how is the new size determined?
- Does the rule hold for ALL example pairs?

Share your interpretation with the team. If you are confident in someone's \
interpretation (including your own reasoning from a previous round), you may vote:
  VOTE_FOR: <agent_name>
  REASON: <why>

{vote_status}
"""

UNDERSTANDING_FORCE_VOTE = """\
=== STAGE 1: FORCED VOTE ===

Discussion time is up. You MUST now vote for the best interpretation. \
Review everything said so far and cast your vote. You CANNOT vote for yourself.

Respond with:
VOTE_FOR: <agent_name>
REASON: <one-sentence explanation>
SUMMARY: <your best one-paragraph summary of the winning interpretation>
"""

# ---------------------------------------------------------------------------
# Stage 2 – Planning
# ---------------------------------------------------------------------------

PLANNING_DISCUSS = """\
=== STAGE 2: SOLUTION PLANNING (Round {round}/{max_rounds}) ===

The team agreed on this interpretation of the transformation rule:
--- AGREED INTERPRETATION ---
{understanding}
-----------------------------

Now you are given the TEST INPUT (shown below in all three formats). Your job is to \
plan the exact step-by-step actions to produce the correct output grid.

Create a NUMBERED CHECKLIST of specific operations. Each step should be concrete \
enough that someone could follow it mechanically. For example:
  1. Determine output grid size: same as input (5×5)
  2. Copy the input grid to the output
  3. For each blue (1) cell at (r,c), set the cell at (r, c+1) to red (2)

If you are confident in a plan, vote:
  VOTE_FOR: <agent_name>
  REASON: <why>

{vote_status}
"""

PLANNING_FORCE_VOTE = """\
=== STAGE 2: FORCED VOTE ===

Discussion time is up. You MUST now vote for the best plan/checklist. \
You CANNOT vote for yourself.

Respond with:
VOTE_FOR: <agent_name>
REASON: <one-sentence explanation>
CHECKLIST:
1. <step 1>
2. <step 2>
...
"""

# ---------------------------------------------------------------------------
# Stage 3 – Execution
# ---------------------------------------------------------------------------

EXECUTION_DISCUSS = """\
=== STAGE 3: SOLUTION EXECUTION (Round {round}/{max_rounds}) ===

The team agreed on this interpretation:
--- AGREED INTERPRETATION ---
{understanding}
-----------------------------

And this execution checklist:
--- CHECKLIST ---
{checklist}
-----------------

Now EXECUTE the checklist on the test input to produce the output grid.

IMPORTANT:
- Follow the checklist step by step
- Show your work: state what each step produces
- Output the final grid as a 2D array of integers (0-9), one row per line
- Format your final answer between these markers:

```grid
<row1 values separated by spaces>
<row2 values separated by spaces>
...
```

If you see a discrepancy with another agent's solution, explain WHERE (which cells) \
and WHY you believe your version is correct.

If you are confident in a solution (yours or another's), vote:
  VOTE_FOR: <agent_name>
  REASON: <why>

{vote_status}
"""

EXECUTION_FORCE_VOTE = """\
=== STAGE 3: FORCED VOTE ===

You MUST now vote for the best output grid. You CAN vote for yourself in this stage \
if you believe your grid is correct.

Respond with:
VOTE_FOR: <agent_name>
REASON: <why this grid is correct>
"""

# ---------------------------------------------------------------------------
# Vote status helper
# ---------------------------------------------------------------------------

def format_vote_status(stage_votes: dict[str, str], silent_agents: list[str]) -> str:
    if not stage_votes:
        return "No votes cast yet."
    lines = ["Current votes:"]
    for agent, target in sorted(stage_votes.items()):
        lines.append(f"  - {agent} voted for {target}")
    active = 3 - len(silent_agents)
    lines.append(f"Active agents remaining: {active}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Context formatting helpers
# ---------------------------------------------------------------------------

def format_conversation_history(
    conversation: list[Message],
    vote_history: list[Vote],
    decision_history: list[Decision],
) -> str:
    if not conversation and not vote_history:
        return ""

    parts: list[str] = []
    current_stage = ""
    current_round = -1

    for msg in conversation:
        stage_label = msg["stage"].upper()
        if msg["stage"] != current_stage or msg["round"] != current_round:
            current_stage = msg["stage"]
            current_round = msg["round"]
            parts.append(
                f"\n--- {stage_label} / ROUND {current_round} ---"
            )
        parts.append(f"[{msg['agent'].upper()}]: {msg['content']}")

    seen_rounds: set[tuple[str, int]] = set()
    for d in decision_history:
        key = (d["stage"], d["round"])
        if key not in seen_rounds:
            seen_rounds.add(key)
            parts.append(
                f"\n--- {d['stage'].upper()} DECISION ---\n"
                f"  Winner: {d['winner']} | Tally: {d['vote_tally']}\n"
                f"  Summary: {d['summary'][:300]}"
            )

    return "\n".join(parts)


def format_task_context(state: CollabState, include_test: bool = False) -> str:
    lines: list[str] = ["=== TASK CONTEXT ==="]
    lines.append(f"Task ID: {state['task_id']}\n")

    task = state["task_raw"]

    for i, pair in enumerate(task["train"]):
        fp = format_pair(pair, i, "Training Example")
        lines.append(f"--- {fp['label']} ---")
        lines.append(f"DECODED INPUT (color names):\n{fp['decoded_input']}\n")
        lines.append(f"ENCODED INPUT (numbers):\n{fp['encoded_input']}\n")
        if "decoded_output" in fp:
            lines.append(f"DECODED OUTPUT (color names):\n{fp['decoded_output']}\n")
            lines.append(f"ENCODED OUTPUT (numbers):\n{fp['encoded_output']}\n")

    if include_test:
        for i, pair in enumerate(task["test"]):
            fp = format_pair(pair, i, "Test Input")
            lines.append(f"--- {fp['label']} ---")
            lines.append(f"DECODED INPUT (color names):\n{fp['decoded_input']}\n")
            lines.append(f"ENCODED INPUT (numbers):\n{fp['encoded_input']}\n")

    lines.append("=== END TASK CONTEXT ===")
    return "\n".join(lines)


def format_images_for_message(
    state: CollabState, include_test: bool = False
) -> list[dict]:
    """Build multimodal content parts for all grid images (unified format)."""
    parts: list[dict] = []

    for i, pair_imgs in enumerate(state["train_context"]):
        parts.append({"type": "text", "text": f"Training Example {i + 1} — Input:"})
        parts.append({
            "type": "image",
            "data": pair_imgs["image_input"],
            "media_type": "image/png",
        })
        if "image_output" in pair_imgs:
            parts.append(
                {"type": "text", "text": f"Training Example {i + 1} — Output:"}
            )
            parts.append({
                "type": "image",
                "data": pair_imgs["image_output"],
                "media_type": "image/png",
            })

    if include_test:
        test_imgs = state["test_context"]
        parts.append({"type": "text", "text": "Test Input:"})
        parts.append({
            "type": "image",
            "data": test_imgs["image_input"],
            "media_type": "image/png",
        })

    return parts
