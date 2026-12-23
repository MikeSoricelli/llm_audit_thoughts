"""Cost accounting (agent / auditor / injected context) and the budget guard."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log
from inspect_ai.model import ModelUsage

from audit_thoughts.config import ExperimentConfig, price_for

_CHARS_PER_TOKEN = 4


@dataclass
class CostBreakdown:
    agent_usd: float
    auditor_usd: float
    agent_in: int
    agent_out: int
    auditor_in: int
    auditor_out: int
    injected_tokens_est: int  # estimate: chars/4 per message x later assistant turns


class BudgetExceeded(Exception):
    pass


def _usd(cfg: ExperimentConfig, model: str, usage: ModelUsage) -> float:
    p_in, p_out = price_for(cfg, model)
    return (usage.input_tokens * p_in + usage.output_tokens * p_out) / 1_000_000


def sample_cost(
    model_usage: dict[str, ModelUsage],
    agent_model: str,
    auditor_model: str,
    injected: list[dict],
    assistant_turns_after: Callable[[int], int],
    cfg: ExperimentConfig,
) -> CostBreakdown:
    """Split usage into agent and auditor cost. Models that are neither (e.g.
    a judge) are ignored here."""
    a_in = a_out = u_in = u_out = 0
    a_usd = u_usd = 0.0
    for model, usage in model_usage.items():
        if model == agent_model:
            a_in += usage.input_tokens
            a_out += usage.output_tokens
            a_usd += _usd(cfg, model, usage)
        elif model == auditor_model:
            u_in += usage.input_tokens
            u_out += usage.output_tokens
            u_usd += _usd(cfg, model, usage)
    est = sum(
        int(m["chars"] / _CHARS_PER_TOKEN * assistant_turns_after(m["after_step"]))
        for m in injected
    )
    return CostBreakdown(a_usd, u_usd, a_in, a_out, u_in, u_out, est)


def spent_usd(log_dir: str, cfg: ExperimentConfig) -> float:
    """Total priced model usage across all .eval logs under log_dir.

    Raises KeyError for a model without a price entry (never undercounts).
    """
    total = 0.0
    for info in list_eval_logs(log_dir):
        log = read_eval_log(info, header_only=True)
        for model, usage in (log.stats.model_usage or {}).items():
            total += _usd(cfg, model, usage)
    return total


def check_budget(spent: float, projected: float, cap: float) -> None:
    if spent + projected > cap:
        raise BudgetExceeded(
            f"spent ${spent:.2f} + projected ${projected:.2f} exceeds cap ${cap:.2f}"
        )


def total_spent(log_dir: str, cfg: ExperimentConfig, results_dir: str = "results") -> float:
    """Inspect-log spend plus judge spend (judge calls are not in Inspect logs)."""
    total = spent_usd(log_dir, cfg)
    judge_file = Path(results_dir) / "judge_cost.json"
    if judge_file.exists():
        total += float(json.loads(judge_file.read_text())["usd"])
    return total
