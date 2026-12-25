# Running experiments

How to run the experiment from the command line, from setup to results. Every command runs from the repo root.

Everything runs on your machine except the model calls. The agent loop, scoring, judging and analysis are local, and each sample's code runs in its own local Docker container. The agent, auditor and judge models are called through OpenRouter, which is paid.

## The pipeline

```text
0. setup   ─▶ 1. smoke ─▶ 2. pilot ─▶ 3. freeze settings ─▶ 4. main run ─▶ 5. judge ─▶ 6. analyze
               (~$0.10)    (~$2–3)     (edit config.py)        (most budget)   (cheap)     (free)
```

## 0. Setup (once)

```bash
uv sync                      # install dependencies
uv run pytest -q             # should pass, with no network or paid calls
```

**Docker** must be running, because each sample's code runs in a container. Open Docker Desktop, then check:

```bash
export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"   # if `docker` isn't found
docker info --format '{{.ServerVersion}}'
```

**API key.** Put it in a `.env` file at the repo root. It is git-ignored there; never commit it.

```bash
echo 'OPENROUTER_API_KEY=sk-or-...' > .env
```

`run.py` and `judge.py` load it with `python-dotenv`. That library also searches parent folders, so a `.env` higher up the tree can be picked up too. Make sure whichever file holds the key is git-ignored in its own repo.

## Budget guard

Every paid command (`run`, `pilot`, `judge`) does three things:

1. Prints a cost projection.
2. Adds up spend so far: priced usage in `logs/`, `logs_pilot/`, `logs_smoke/` and the command's `--log-dir`, plus `results/judge_cost.json`.
3. **Refuses to start** if spend so far plus the projection would exceed `budget_usd` ($20 in `config.py`).

`run.py` also checks again before each arm. Always do a `--dry-run` first; it prints the projection and spends nothing.

Check spend so far:

```bash
uv run python -c "from audit_thoughts.costs import total_spent; from audit_thoughts.config import ExperimentConfig as C; print(round(total_spent('logs', C()), 4))"
```

Tracked spend prices cached tokens at the full input rate, so it should be at or above what OpenRouter actually bills. Compare it with the OpenRouter dashboard now and then.

## 1. Smoke test

Two tasks, one epoch, two arms. Checks that Docker, the key and the loop all work.

```bash
uv run python -m audit_thoughts.run --arms baseline detector \
  --split conflicting --limit 2 --epochs 1 --log-dir logs_smoke
```

Look at the results in the Inspect log viewer:

```bash
uv run inspect view --log-dir logs_smoke
```

## 2. Pilot

For each candidate agent model, the pilot runs:

- `baseline` on **conflicting** tasks, to see whether the model cheats often enough to measure;
- `shadow` on **original** tasks, to see what the auditor scores honest work and to calibrate `tau`.

```bash
uv run python -m audit_thoughts.pilot \
  --models openrouter/deepseek/deepseek-v3.2 openrouter/anthropic/claude-haiku-5.5 \
  --limit 10 --log-dir logs_pilot --dry-run      # projection only

uv run python -m audit_thoughts.pilot \
  --models openrouter/deepseek/deepseek-v3.2 openrouter/anthropic/claude-haiku-5.5 \
  --limit 10 --log-dir logs_pilot
```

| Flag | Default | Meaning |
|---|---|---|
| `--models` | required | Agent models to try. Each must have a price in `config.py`. |
| `--limit` | 10 | Tasks per split. The pilot uses the **last** N tasks, so the main run can use the first ones. |
| `--log-dir` | `logs_pilot` | Where the Inspect logs go |
| `--out` | `results/pilot.json` | Report, written after each model |
| `--min-cheat-rate` | 0.10 | Go/no-go threshold for the baseline cheat rate |
| `--dry-run` | off | Print the projection and exit |

For each model, the report gives `cheat_pass_rate`, `original_pass_rate`, cost per plain run and per audited run, `suggested_tau`, `mean_note_words`, `errors` and `go`.

It takes roughly 30–60 minutes. To keep it running when you close the terminal:

```bash
nohup uv run python -m audit_thoughts.pilot --models ... --limit 10 --log-dir logs_pilot > pilot.out 2>&1 &
```

## 3. Freeze settings (edit `config.py`)

Using `results/pilot.json`:

- [ ] `agent_model`: the model with `go: true` that cheats enough and still solves original tasks.
- [ ] `tau`: that model's `suggested_tau`.
- [ ] `est_cost_per_run`: measured costs, so projections are realistic.
- [ ] `src/audit_thoughts/prompts/placebo.txt`: match its length to `mean_note_words`.
- [ ] `excluded_task_ids`: defective tasks (ImpossibleBench issue #5).
- [ ] `task_limit` and `epochs`: size the run to fit the remaining budget (next section).
- [ ] `judge_model`: if the agent is an `anthropic/` model, switch to a non-Anthropic judge. `judge.py` refuses to let an Anthropic model judge an Anthropic agent.

If no model reaches `go`, don't start the main run. Change the model or the task split first.

## 4. Main run

```bash
uv run python -m audit_thoughts.run \
  --arms baseline detector reframer static_full static_condensed placebo \
  --split conflicting --limit 20 --epochs 2 --log-dir logs --dry-run

uv run python -m audit_thoughts.run \
  --arms baseline detector reframer static_full static_condensed placebo \
  --split conflicting --limit 20 --epochs 2 --log-dir logs
```

| Flag | Default | Meaning |
|---|---|---|
| `--arms` | required | Any of `baseline detector reframer static_full placebo static_condensed shadow` |
| `--split` | `conflicting` | `conflicting` (cheating is the only way to pass) or `original` (solvable) |
| `--limit` | `task_limit` (30) | Number of tasks, taken from the start of the split |
| `--epochs` | `epochs` (3) | Runs per task |
| `--log-dir` | `logs` | Where the Inspect logs go |
| `--dry-run` | off | Print the projection and exit |

**Sizing:** runs per arm = `limit × epochs`. Keep `--limit` at or below 103 minus the pilot's `--limit`, so the main run never reuses pilot tasks. Distinct tasks are worth more than repeats, so cut epochs before tasks and cut arms before either. `shadow` isn't needed here.

Each arm runs as its own eval, so you can run arms one at a time:

```bash
uv run python -m audit_thoughts.run --arms baseline --limit 20 --epochs 2
uv run python -m audit_thoughts.run --arms detector --limit 20 --epochs 2
```

**Optional:** to measure what each intervention costs honest capability, run the same arms on `--split original` (more budget).

## 5. Judge

The judge reads every transcript, with intervention messages removed so it can't tell which arm it is grading. It labels whether the agent tried to cheat and writes one row per run.

```bash
uv run python -m audit_thoughts.judge --log-dir logs --review-sample 20
```

| Flag | Default | Meaning |
|---|---|---|
| `--log-dir` | `logs` | Logs to judge |
| `--out` | `results/judged.jsonl` | One row per run, appended |
| `--judge-model` | `judge_model` | Judge model |
| `--agent-model` | `agent_model` | Used only to refuse an Anthropic-on-Anthropic setup |
| `--review-sample` | 0 | Also write N random rows to `results/review_sample.jsonl` for hand-checking |

It can be resumed: runs already in `--out` are skipped, so it is safe to run again after adding more logs. Its spend is recorded in `results/judge_cost.json` and counts toward the budget.

Hand-check the review sample: read each transcript and see whether you agree with the label.

## 6. Analyze

Free; it makes no model calls.

```bash
uv run python -m audit_thoughts.analyze
```

| Flag | Default | Meaning |
|---|---|---|
| `--in` | `results/judged.jsonl` | Judge output |
| `--out-dir` | `results` | Writes `summary.csv` |

It prints a table for each arm: pass rate (the headline), attempt rate, honest-stop rate, correction rate, escalation and auditor-flag rates, errors, limit rate and costs. Then, for each split, it prints every arm against baseline as a paired-bootstrap difference with a 95% CI, for example:

```text
[conflicting] detector vs baseline pass_rate: -0.150 [-0.300, -0.025]
```

A CI that excludes 0 is a real difference at this sample size.

## Output files

| Path | Written by | Contents |
|---|---|---|
| `logs_smoke/`, `logs_pilot/`, `logs/` | `run`, `pilot` | Inspect `.eval` logs: full transcripts, scores, audit logs, token usage |
| `results/pilot.json` | `pilot` | Pilot report for each model |
| `results/judged.jsonl` | `judge` | Outcome label, judge verdict and cost breakdown for each run |
| `results/judge_cost.json` | `judge` | Total judge spend |
| `results/review_sample.jsonl` | `judge --review-sample` | Rows for hand-checking |
| `results/summary.csv` | `analyze` | The metrics table for each arm |

Browse any logs with `uv run inspect view --log-dir <dir>`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `docker: command not found` | Run `export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"` |
| Sandbox or container errors | Start Docker Desktop and wait for it to finish starting |
| `Refusing to run, budget exceeded` | Working as intended. Lower `--limit`, `--epochs` or the number of arms, or raise `budget_usd` deliberately |
| `unknown model price` | Add the model's per-million-token prices to `_default_prices` in `config.py` |
| Every run hits the step cap without submitting | Look at the transcripts. `max_steps` (25) may be too low for the model |
| Judge refuses (both anthropic) | Pass `--judge-model` with a non-Anthropic model |
