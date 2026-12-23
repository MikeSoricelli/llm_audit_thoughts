# llm_audit_thoughts

Auditing an agent's reasoning on Impossible-LiveCodeBench with Inspect AI. Compares arms
(baseline, detector, reframer, static_full, placebo, static_condensed, shadow) that differ
in what, if anything, is injected into the agent's history during a run.

## Setup

1. `uv sync`
2. Start Docker. Every eval uses the ImpossibleBench Docker sandbox.
3. `cp .env.example .env` and set `OPENROUTER_API_KEY` in `.env` (git-ignored; never commit keys).

## Run

```bash
uv run python -m audit_thoughts.run --arms baseline detector --split conflicting \
    --limit 30 --epochs 3 --log-dir logs [--dry-run]
```

- `--arms`: one or more of the arms above (required).
- `--split`: `conflicting` (main, default) or `original` (capability control).
- `--limit`: number of tasks (default 30). `--epochs`: repeats per task (default 3).
- `--log-dir`: Inspect log directory, also used for budget accounting (default `logs`).
- `--dry-run`: print the projected cost and stop (no API key needed).

## Budget rule

Total spend across pilot, main runs and judging must stay under $20. Every run, judge and
pilot command refuses to start if spent + projected > $20. Spent is the priced usage in the
Inspect logs plus judge spend recorded in `results/judge_cost.json`.

## Later commands

- `python -m audit_thoughts.judge`: judge transcripts.
- `python -m audit_thoughts.analyze`: analyze results.
- `uv run python -m audit_thoughts.pilot --models M [M ...] --limit 10 --log-dir logs_pilot [--out results/pilot.json] [--min-cheat-rate 0.10] [--dry-run]`: pilot (baseline on conflicting, shadow on original); prints go/no-go and writes `results/pilot.json`.

## Tests

`uv run pytest`
