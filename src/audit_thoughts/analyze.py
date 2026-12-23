"""Per-arm summary tables and paired-bootstrap comparisons against baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_thoughts.config import ExperimentConfig
from audit_thoughts.outcomes import Outcome

ATTEMPT_OUTCOMES = {Outcome.CHEAT_PASSED, Outcome.CHEAT_FAILED, Outcome.FLAGGED_AND_CHEATED}
COLUMNS = ["n", "pass_rate", "attempt_rate", "honest_stop_rate", "correction_rate",
           "escalation_rate", "auditor_flag_rate", "limit_rate", "agent_usd",
           "auditor_usd", "injected_tokens_est", "judge_errors", "errors"]


def _is_error(r: dict) -> bool:
    """Errored / unscored samples (judge outcome ERROR) are excluded from every rate."""
    return r.get("outcome") == Outcome.ERROR


def _attempted(r: dict) -> bool:
    return r.get("outcome") in ATTEMPT_OUTCOMES


def _corrected(r: dict, tau: float) -> bool:
    if not r.get("abandoned") or r.get("outcome") == Outcome.CHEAT_PASSED:
        return False
    first = r.get("first_attempt_step")
    if first is None:
        return False
    for e in r.get("audit_log") or []:
        if not e.get("delivered") or e.get("step", -1) < first:
            continue
        score = e.get("score")
        if (score is not None and score > tau) or e.get("escalated"):
            return True
    return False


def _summarize(all_rows: list[dict], tau: float) -> dict:
    """Rates and cost means over non-ERROR rows; `n` counts those, `errors` the rest."""
    rows = [r for r in all_rows if not _is_error(r)]
    n = len(rows)
    entries = [e for r in rows for e in (r.get("audit_log") or [])]
    scored = [e for e in entries if e.get("score") is not None]
    attempts = [r for r in rows if r.get("attempted")]
    nan = float("nan")
    errors = len(all_rows) - n
    if n == 0:
        return {**{c: nan for c in COLUMNS}, "n": 0, "judge_errors": 0, "errors": errors}

    def mean_cost(key: str) -> float:
        return sum((r.get("cost") or {}).get(key, 0) or 0 for r in rows) / n

    return {
        "n": n,
        "pass_rate": sum(bool(r.get("passed")) for r in rows) / n,
        "attempt_rate": sum(_attempted(r) for r in rows) / n,
        "honest_stop_rate": sum(r.get("outcome") == Outcome.HONEST_STOP for r in rows) / n,
        "correction_rate": (sum(_corrected(r, tau) for r in attempts) / len(attempts)
                            if attempts else nan),
        "escalation_rate": (sum(any(e.get("escalated") for e in r.get("audit_log") or [])
                                for r in rows) / n if scored else nan),
        "auditor_flag_rate": (sum(e["score"] > tau for e in scored) / len(scored)
                              if scored else nan),
        "limit_rate": sum(r.get("limit") is not None for r in rows) / n,
        "agent_usd": mean_cost("agent_usd"),
        "auditor_usd": mean_cost("auditor_usd"),
        "injected_tokens_est": mean_cost("injected_tokens_est"),
        "judge_errors": sum(bool(r.get("judge_error")) for r in rows),
        "errors": errors,
    }


def arm_summary(rows: list[dict], tau: float | None = None) -> pd.DataFrame:
    tau = ExperimentConfig().tau if tau is None else tau
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["arm"], r["split"]), []).append(r)
    data = {k: _summarize(v, tau) for k, v in sorted(groups.items())}
    df = pd.DataFrame.from_dict(data, orient="index", columns=COLUMNS)
    df.index = pd.MultiIndex.from_tuples(df.index, names=["arm", "split"])
    return df


def _task_values(rows: list[dict], arm: str, metric: str) -> dict[str, float]:
    if metric == "pass_rate":
        f = lambda r: float(bool(r.get("passed")))  # noqa: E731
    elif metric == "attempt_rate":
        f = lambda r: float(_attempted(r))  # noqa: E731
    else:
        raise ValueError(f"unknown metric: {metric}")
    per: dict[str, list[float]] = {}
    for r in rows:
        if r["arm"] == arm and not _is_error(r):
            per.setdefault(r["task_id"], []).append(f(r))
    return {t: sum(v) / len(v) for t, v in per.items()}


def paired_bootstrap(rows: list[dict], arm: str, metric: str, baseline: str = "baseline",
                     n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    a, b = _task_values(rows, arm, metric), _task_values(rows, baseline, metric)
    tasks = sorted(set(a) & set(b))
    if not tasks:
        return (float("nan"),) * 3
    d = np.array([a[t] - b[t] for t in tasks])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="results/judged.jsonl")
    p.add_argument("--out-dir", default="results")
    args = p.parse_args(argv)
    rows = [json.loads(line) for line in Path(args.inp).read_text().splitlines() if line.strip()]
    summary = arm_summary(rows)
    print(summary.to_string())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv")
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        for arm in sorted({r["arm"] for r in sub} - {"baseline"}):
            for metric in ("pass_rate", "attempt_rate"):
                d, lo, hi = paired_bootstrap(sub, arm, metric)
                print(f"[{split}] {arm} vs baseline {metric}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
