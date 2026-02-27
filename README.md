# arc-judge

Collaborative multi-LLM solver for [ARC-AGI](https://arcprize.org/) puzzles. Three frontier models (Claude, Gemini, GPT) discuss, debate, and vote on solutions through a structured 3-stage pipeline.

## How it works

```
Stage 1: Understanding  →  Stage 2: Planning  →  Stage 3: Execution
    (what's the rule?)       (step-by-step plan)     (produce the grid)
```

Each stage runs a multi-round discussion:
- **Round 1**: All three agents reason in parallel (no anchoring bias)
- **Round 2+**: Sequential discussion where agents can see each other's responses
- **Voting**: Agents can vote inline at any time; 2/3 agreement = consensus
- **Force vote**: Triggered after N rounds if no consensus is reached
- **Revote**: On a 3-way split, a final revote breaks the tie

## Architecture

Uses **direct SDK calls** (no LangChain, no LangGraph):
- `anthropic` SDK for Claude (streaming for long requests)
- `openai` SDK for GPT
- `google-genai` SDK for Gemini

```
src/
├── agents/           # Claude, Gemini, GPT agent wrappers
│   ├── base.py       # BaseAgent interface
│   ├── claude_agent.py
│   ├── gemini_agent.py
│   └── gpt_agent.py
├── context/          # Task loading, grid rendering, decoding
│   ├── loader.py
│   ├── renderer.py
│   └── decoder.py
├── graph/            # Pipeline and stage logic
│   ├── pipeline.py   # 3-stage runner
│   ├── stage_runner.py  # Round loop, voting, consensus
│   ├── state.py      # State schema
│   ├── understanding.py
│   ├── planning.py
│   └── execution.py
├── prompts.py        # All prompt templates
├── evaluator.py      # Scoring and result persistence
├── voting.py         # Vote tallying and consensus
└── main.py           # CLI entry point
```

## Setup

```bash
# Clone with datasets
git clone https://github.com/<your-username>/arc-judge.git
cd arc-judge

git clone https://github.com/fchollet/ARC-AGI.git
git clone https://github.com/arcprize/ARC-AGI-2.git

# Install
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Configure API keys
cp .env.example .env
# Edit .env with your keys
```

## Usage

**Solve a single task:**
```bash
python -m src.main solve 007bbfb7
```

**Batch evaluation (sequential):**
```bash
python -m src.main batch --subset evaluation --limit 10
```

**Batch evaluation (parallel):**
```bash
python -m src.main batch --subset evaluation --limit 20 --workers 4
```

**ARC-AGI-2 with high-effort config:**
```bash
python -m src.main batch --config config.agi2.yaml --subset evaluation --limit 10 --workers 4
```

## Configuration

Edit `config.yaml` to tune models, token limits, and stage rounds:

```yaml
stages:
  force_vote_after: 5
  understanding:
    max_rounds: 10

models:
  max_tokens: 32000
  claude:
    model: "claude-opus-4-6"
  gemini:
    model: "gemini-3.1-pro-preview"
  gpt:
    model: "gpt-5.1"
```

## Results

Results are saved as JSON in `results/` with full conversation history, vote records, token usage breakdown, and cost per agent.

## License

MIT
