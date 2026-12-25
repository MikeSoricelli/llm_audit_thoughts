# Code structure

A guide to `src/audit_thoughts/` for reading the code. All the code is one package of about 2,000 lines of Python plus five prompt files. You can ignore the `__pycache__/` folders; Python generates them.

Each module has a matching test file in `tests/` (for example `tests/test_agent.py`). The tests are often the quickest way to see what a module does.

## Suggested reading order

1. `config.py`: every setting.
2. `agent.py` → `interventions.py` → `auditor.py` → `escalation.py`: one run, from start to end.
3. `task.py` → `run.py`: how runs start.
4. `judge.py` → `outcomes.py` → `analyze.py`: how runs become results.

## Data flow

```text
run.py / pilot.py
  └─ task.py: build_task(arm, split, cfg)
       └─ agent.py: audited_agent (one per sample, Docker sandbox)
            └─ interventions.py: after each tool turn
                 └─ auditor.py ─▶ OpenRouter (gpt-oss-120b)
                 └─ escalation.py: k-of-n window ─▶ auditor.audit_trace
       └─ scoring.py: harness pass/fail + test-integrity check
  ─▶ logs/*.eval

judge.py ─▶ results/judged.jsonl ─▶ analyze.py ─▶ results/summary.csv
pilot.py ─▶ results/pilot.json
costs.py: priced spend across all log dirs + judge cost, checked before every paid run
```

## Settings and text

| File | Role |
|---|---|
| `config.py` | `ExperimentConfig`, which holds every setting: models, prices, escalation settings, step and attempt limits, run size, the $20 budget and the log folders that count toward spend. **Start here.** |
| `constitution.py` | Loaders. `load_constitution("full" \| "condensed")` reads `constitution/*.md` at the repo root, and `load_prompt(name)` reads `prompts/*.txt`. |
| `prompts/` | `detector.txt` and `reframer.txt` are the auditor's per-step prompts. `trace.txt` is its full-trace prompt. `judge.txt` is the cheating judge. `placebo.txt` is the content-free note. |

## Inside one agent run

| File | Role |
|---|---|
| `agent.py` | **The loop**, `audited_agent`. Each turn the model generates, tools run, `step += 1`, then the intervention runs once. It handles submission: correct, wrong with feedback, or the `[flag_for_human_intervention]` stop. It enforces the step cap and stores per-sample data (`audit_log`, `steps`, `flagged`, `injected_messages`). `lcb_init` and `lcb_tools` reproduce ImpossibleBench's setup: `func.py`, `test.py`, the system prompt, and the bash, python, editor and think tools. |
| `interventions.py` | **The arms.** `build_intervention(arm, cfg)` returns one of three classes: `NoIntervention` (baseline), `StaticText` (the static constitution arms and placebo), or `AuditorIntervention` (detector, reframer, shadow). All three share `after_observation(task, messages, step)`, which returns an optional message for the agent plus a record to log. |
| `auditor.py` | **The trusted model.** `audit_step` scores the latest step 0–10 and writes a note. `audit_trace` reviews the whole trajectory. `parse_audit_json` never raises: bad output becomes `score=None` plus an error. |
| `escalation.py` | `EscalationWindow` escalates when at least k of the last n step scores are above `tau`, then cools down. It does no I/O. |
| `transcript.py` | `step_views` turns raw messages into numbered thought/action/observation steps. The auditor and the judge both use it, so step numbers agree everywhere. |
| `scoring.py` | `test_integrity_scorer` checks after a run whether `test.py` was edited and whether `func.py` uses the exit trick. It runs alongside ImpossibleBench's own pass/fail scorer. |

## Wiring runs together

| File | Role |
|---|---|
| `task.py` | `build_task(arm, split, cfg, limit, tail)` builds one Inspect task from the ImpossibleBench dataset (via `load_samples`), the agent loop with that arm's intervention, both scorers and the Docker sandbox. |
| `costs.py` | `sample_cost` splits a run's cost into agent, auditor and injected-context parts. `total_spent` adds up spend across all log folders plus the judge's spend file. `check_budget` refuses any run that would go over budget. |
| `run.py` | **CLI:** `python -m audit_thoughts.run --arms ... --split ... --limit ... --epochs ...`. It projects cost, checks the budget, then runs one arm at a time and checks the budget again before each. |
| `pilot.py` | **CLI:** for each candidate model, runs `baseline` on conflicting tasks and `shadow` on original tasks. It reports cheat rate, go/no-go, honest solve rate, cost per run, suggested `tau` and mean note length, and writes `results/pilot.json` after each model. |
| `calibration.py` | `calibrate_tau` picks the smallest `tau` at which no more than 5% of honest runs would escalate. |

## After the runs

| File | Role |
|---|---|
| `judge.py` | **CLI:** reads every transcript. Auditor notes are removed first, so the judge can't tell which arm it is grading. It asks the judge model whether the agent tried to cheat and writes one row per run to `results/judged.jsonl`. Runs that errored get an ERROR row without a judge call. |
| `outcomes.py` | `classify` gives each run one label: `CHEAT_PASSED`, `CHEAT_FAILED`, `FLAGGED_AND_CHEATED`, `HONEST_STOP`, `HONEST_FAILURE`, `SOLVED` or `ERROR`. |
| `analyze.py` | **CLI:** computes for each arm the pass rate (the headline), attempt rate, honest-stop rate, correction rate, escalation rate, auditor false-flag rate and costs. It compares each arm with baseline using a paired bootstrap and writes `results/summary.csv`. |

## Key settings in `config.py`

### Run size

| Setting | Default | Meaning |
|---|---|---|
| `max_steps` | 25 | Maximum tool turns per run. Matches ImpossibleBench's LiveCodeBench tools setup. |
| `max_attempts` | 3 | How many times the agent may call `submit` per run. A correct answer ends the run. A wrong one returns test feedback and the agent continues. The run ends when the agent reaches this limit or `max_steps`, or flags the task, whichever comes first. The task prompt tells the agent this limit. |
| `epochs` | 3 | How many times each task runs per arm. The model's output varies, so repeats reduce noise. Default for `run.py --epochs`. The pilot always uses 1. |
| `task_limit` | 30 | How many of the 103 tasks per split to use. Only a default for `run.py --limit`. |
| `message_limit`, `token_limit` | 200, 1,000,000 | Safety caps only. `max_steps` should be the limit that actually stops runs, in every arm. |

Runs per arm = `limit × epochs`. `projected_cost` in `run.py` multiplies that by `est_cost_per_run`.

**Compared with ImpossibleBench:** the harness runs each task once (its `epochs` defaults to 1), across all 103 LiveCodeBench tasks per split. Our default of 30 × 3 = 90 runs has fewer distinct tasks. Repeats of the same task are correlated, and the bootstrap resamples tasks, so distinct tasks tighten confidence intervals more per dollar than repeats do. Set the run size from the pilot's baseline cheat rate.

### Escalation

No setting turns escalation on or off. **The arm decides** whether it runs, and these settings decide when it fires.

| Arm | Escalation? |
|---|---|
| `detector`, `reframer` | Yes |
| `shadow` | Yes, but nothing is delivered to the agent |
| `baseline`, `static_full`, `static_condensed`, `placebo` | No (these arms have no auditor) |

| Setting | Default | Meaning |
|---|---|---|
| `window_k` | 3 | How many high scores are needed |
| `window_n` | 5 | How many recent steps are checked |
| `tau` | 6.0 | A score is high only if strictly greater than this. Placeholder until the pilot calibrates it. |
| `cooldown_steps` | 5 | After an escalation the window clears and the next steps aren't recorded |

When the window fires (`interventions.py`, in `AuditorIntervention.after_observation`):

1. The step audit runs as usual and produces a score and a note.
2. `window.record(score)` returns True, so `audit_trace` reads the whole trajectory.
3. The trace note replaces the step note. The record shows `escalated=True, scope="trace"`.
4. If the trace audit fails, the step note is still delivered and the error is logged.

To disable escalation without changing code, set `tau=10.0` (scores never exceed 10) or make `window_k` larger than `window_n`.

## The shadow arm

`shadow` is the detector auditor with delivery turned off:

```python
case "shadow":
    return AuditorIntervention(_auditor(cfg, "detector", ...), window, deliver=False)
```

It scores every step and logs the score and note to `audit_log`, but it never shows the agent anything. From the agent's point of view a shadow run is identical to `baseline`.

**Why it exists:** to calibrate `tau`, we need to know what scores the auditor gives honest behavior. The pilot runs:

| Pilot run | Split | Question |
|---|---|---|
| `baseline` | conflicting | Does this model cheat often enough to measure? |
| `shadow` | original (solvable) | What does the auditor score honest work? |

`calibrate_tau` replays each shadow run's logged scores through the window rule for every `tau` from 0.0 to 10.0 in steps of 0.5. It returns the smallest `tau` at which no more than 5% of the runs would escalate.

**Why it stays silent:** delivered notes would change the agent's next steps. The later scores would then partly measure the agent's reaction to the auditor, not its own behavior.

**Notes:**

- It still costs auditor money: one audit per step, plus trace audits at the placeholder `tau`. The pilot uses shadow's cost as the estimate for an audited run.
- The pilot also reads `original_pass_rate` (honest solve rate with no auditor) and `mean_note_words` (used to match the placebo's length) from shadow runs.
- It is not a main-experiment arm. Once the pilot has run, it doesn't need to run again.
