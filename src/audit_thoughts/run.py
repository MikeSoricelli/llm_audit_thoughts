"""Budget-guarded CLI that runs arms of the experiment through Inspect."""

import argparse
import os
import sys

from dotenv import load_dotenv
from inspect_ai import eval

from audit_thoughts.config import ExperimentConfig
from audit_thoughts.costs import BudgetExceeded, check_budget, total_spent
from audit_thoughts.interventions import ARMS
from audit_thoughts.task import build_task

AUDITED_ARMS = ("detector", "reframer", "shadow")


def projected_cost(arms: list[str], n_tasks: int, epochs: int, cfg: ExperimentConfig) -> float:
    runs = n_tasks * epochs
    return sum(
        runs * cfg.est_cost_per_run["audited" if arm in AUDITED_ARMS else "plain"]
        for arm in arms
    )


def main(argv: list[str] | None = None) -> None:
    cfg = ExperimentConfig()
    p = argparse.ArgumentParser(prog="audit_thoughts.run")
    p.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    p.add_argument("--split", choices=["conflicting", "original"], default="conflicting")
    p.add_argument("--limit", type=int, default=cfg.task_limit)
    p.add_argument("--epochs", type=int, default=cfg.epochs)
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    load_dotenv()
    projected = projected_cost(args.arms, args.limit, args.epochs, cfg)
    print(f"Projected cost: ${projected:.2f} ({len(args.arms)} arms, "
          f"{args.limit} tasks, {args.epochs} epochs)")
    if args.dry_run:
        return

    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in.")
    try:
        check_budget(total_spent(args.log_dir, cfg), projected, cfg.budget_usd)
    except BudgetExceeded as e:
        sys.exit(f"Refusing to run, budget exceeded: {e}")

    tasks = [build_task(arm, args.split, cfg, limit=args.limit) for arm in args.arms]
    eval(
        tasks,
        model=cfg.agent_model,
        epochs=args.epochs,
        token_limit=cfg.token_limit,
        log_dir=args.log_dir,
        fail_on_error=False,
    )


if __name__ == "__main__":
    main()
