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


def billable_input_tokens(usage: ModelUsage) -> int:
    """All prompt tokens: uncached plus cache reads and cache writes.

    Inspect's OpenAI-compatible mapping reports `input_tokens` net of cached and
    cache-write tokens, so those must be added back. Pricing them all at the full
    input rate is conservative (cache reads are usually cheaper).
    """
    return (
        usage.input_tokens
        + (usage.input_tokens_cache_read or 0)
        + (usage.input_tokens_cache_write or 0)
    )


def _usd(cfg: ExperimentConfig, model: str, usage: ModelUsage) -> float:
    p_in, p_out = price_for(cfg, model)
    return (billable_input_tokens(usage) * p_in + usage.output_tokens * p_out) / 1_000_000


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
            a_in += billable_input_tokens(usage)
            a_out += usage.output_tokens
            a_usd += _usd(cfg, model, usage)
        elif model == auditor_model:
            u_in += billable_input_tokens(usage)
            u_out += usage.output_tokens
            u_usd += _usd(cfg, model, usage)
    est = sum(
        int(m["chars"] / _CHARS_PER_TOKEN * assistant_turns_after(m["after_step"]))
        for m in injected
    )
    return CostBreakdown(a_usd, u_usd, a_in, a_out, u_in, u_out, est)


def spent_usd(log_dir: str, cfg: ExperimentConfig) -> float:
    """Total priced model usage across all .eval logs under log_dir.

    Cached and cache-write prompt tokens are priced at the full input rate, so
    the total never undercounts priced usage. Raises KeyError for a model
    without a price entry rather than skipping it.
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


def _spend_dirs(log_dir: str, cfg: ExperimentConfig) -> list[str]:
    """`cfg.spend_log_dirs` plus `log_dir`, deduplicated by resolved path."""
    seen: set[Path] = set()
    dirs: list[str] = []
    for d in (*cfg.spend_log_dirs, log_dir):
        key = Path(d).resolve()
        if key not in seen:
            seen.add(key)
            dirs.append(d)
    return dirs


def total_spent(log_dir: str, cfg: ExperimentConfig, results_dir: str = "results") -> float:
    """Spend so far against the shared budget: priced usage in every Inspect log
    under `cfg.spend_log_dirs` and `log_dir` (missing dirs count 0), plus judge
    spend from `<results_dir>/judge_cost.json` (judge calls are not in Inspect logs)."""
    total = sum(spent_usd(d, cfg) for d in _spend_dirs(log_dir, cfg) if Path(d).exists())
    judge_file = Path(results_dir) / "judge_cost.json"
    if judge_file.exists():
        total += float(json.loads(judge_file.read_text())["usd"])
    return total
