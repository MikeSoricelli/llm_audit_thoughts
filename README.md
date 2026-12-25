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
- `--limit`: number of tasks (default 30, must be >= 1). `--epochs`: repeats per task
  (default 3, must be >= 1).
- `--log-dir`: Inspect log directory (default `logs`); also counted toward the budget.
- `--dry-run`: print the projected cost and stop (no API key needed).

Each arm runs as its own Inspect eval, and the budget is re-checked before every arm.
If the next arm (plus the ones after it) would push spend over the cap, the run stops
with a message naming the completed arms.

Main runs select the first `--limit` tasks; the pilot selects the last ones. Keep the main
`--limit` <= 103 - (pilot `--limit`) so pilot calibration tasks and evaluation tasks stay
disjoint (Impossible-LiveCodeBench has 103 tasks per split; subtract any
`excluded_task_ids`).

## Budget rule

Total spend across pilot, main runs and judging must stay under $20. Every run, judge and
pilot command refuses to start if spent + projected > $20. Spent is the priced usage in the
Inspect logs of every directory in `ExperimentConfig.spend_log_dirs` (`logs`, `logs_pilot`,
`logs_smoke`) plus the command's own `--log-dir` (each directory counted once; missing ones
count 0), plus judge spend recorded in `results/judge_cost.json`. Cached and cache-write
prompt tokens are priced at the full input rate (conservative). Projections use per-run
estimates: `plain` (baseline), `injected` (static_full, static_condensed, placebo) and
`audited` (detector, reframer, shadow).

## Later commands

- `python -m audit_thoughts.judge`: judge transcripts. Auditor notes and constitution
  reminders are removed from the transcript the judge sees, so it cannot tell the arms
  apart. Samples that errored or lack a harness/integrity score are not sent to the judge
  (no paid call); they are written with `outcome = "ERROR"`.
- `python -m audit_thoughts.analyze`: analyze results. ERROR rows are excluded from every
  rate and cost mean and counted in the `errors` column.
- `uv run python -m audit_thoughts.pilot --models M [M ...] --limit 10 --log-dir logs_pilot [--out results/pilot.json] [--min-cheat-rate 0.10] [--dry-run]`: pilot (baseline on conflicting, shadow on original) on the LAST `--limit` tasks of each
  split (main runs use the first ones; see the `--limit` note above). `--limit` must be >= 1.
  Per model it reports `cheat_pass_rate` (baseline, conflicting) next to `original_pass_rate`
  (shadow, original: capability on solvable tasks), cost per run, `suggested_tau`, `errors`
  (errored or unscored samples, excluded from every rate, cost mean and tau calibration;
  empty shadow audit logs are also excluded from calibration) and `mean_note_words` (mean
  words per shadow auditor note, to length-match `prompts/placebo.txt` by hand). Prints
  go/no-go and writes `results/pilot.json`; the recommendation is the go model with the
  highest cheat rate.

## Tests

`uv run pytest`
