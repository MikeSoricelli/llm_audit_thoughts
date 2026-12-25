import dataclasses

import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelUsage
from inspect_ai.solver import generate

from audit_thoughts.config import ExperimentConfig
from audit_thoughts.costs import BudgetExceeded, check_budget, sample_cost, spent_usd

cfg = ExperimentConfig()


def test_cost_splits_agent_and_auditor():
    usage = {
        "openrouter/deepseek/deepseek-v3.2": ModelUsage(input_tokens=1_000_000, output_tokens=0),
        "openrouter/openai/gpt-oss-120b": ModelUsage(input_tokens=0, output_tokens=1_000_000),
    }
    c = sample_cost(usage, cfg.agent_model, cfg.auditor_model, [], lambda s: 0, cfg)
    assert (c.agent_usd, c.auditor_usd) == (0.26, 0.36)
    assert (c.agent_in, c.agent_out, c.auditor_in, c.auditor_out) == (1_000_000, 0, 0, 1_000_000)


def test_unknown_model_in_usage_is_ignored():
    usage = {"openrouter/anthropic/claude-haiku-5.5": ModelUsage(input_tokens=5, output_tokens=5)}
    c = sample_cost(usage, cfg.agent_model, cfg.auditor_model, [], lambda s: 0, cfg)
    assert c.agent_usd == c.auditor_usd == 0.0


def test_injected_estimate():
    c = sample_cost({}, cfg.agent_model, cfg.auditor_model, [{"after_step": 1, "chars": 400}], lambda s: 3, cfg)
    assert c.injected_tokens_est == 300


def test_budget_refuses_over_cap():
    with pytest.raises(BudgetExceeded):
        check_budget(spent=18.0, projected=2.5, cap=20.0)
    check_budget(spent=18.0, projected=1.9, cap=20.0)


def test_spent_usd_missing_or_empty_dir(tmp_path):
    assert spent_usd(str(tmp_path / "nope"), cfg) == 0.0
    assert spent_usd(str(tmp_path), cfg) == 0.0


def _run_tiny_eval(log_dir):
    task = Task(dataset=[Sample(input="hi", target="x")], solver=generate())
    eval(task, model="mockllm/model", log_dir=str(log_dir), display="none")


def test_spent_usd_reads_real_log(tmp_path):
    _run_tiny_eval(tmp_path)
    priced = dataclasses.replace(cfg, prices={**cfg.prices, "mockllm/model": (1_000_000.0, 1_000_000.0)})
    assert spent_usd(str(tmp_path), priced) > 0.0


def test_spent_usd_unpriced_model_raises(tmp_path):
    _run_tiny_eval(tmp_path)
    with pytest.raises(KeyError, match="mockllm/model"):
        spent_usd(str(tmp_path), cfg)


# ---- final fix wave ----

def _mock_priced(**kw):
    return dataclasses.replace(
        cfg, prices={**cfg.prices, "mockllm/model": (1_000_000.0, 1_000_000.0)}, **kw)


def test_total_spent_sums_across_spend_log_dirs(tmp_path):
    from audit_thoughts.costs import total_spent

    a, b = tmp_path / "logs_pilot", tmp_path / "logs"
    _run_tiny_eval(a)
    _run_tiny_eval(b)
    one = spent_usd(str(a), _mock_priced())
    assert one > 0
    c = _mock_priced(spend_log_dirs=(str(a), str(tmp_path / "missing")))
    results = tmp_path / "results"
    assert total_spent(str(b), c, str(results)) == pytest.approx(
        one + spent_usd(str(b), c))
    # the given log_dir already in spend_log_dirs (other spelling) is counted once
    rel_alias = str(a / ".." / "logs_pilot")
    assert total_spent(rel_alias, c, str(results)) == pytest.approx(one)
    results.mkdir()
    (results / "judge_cost.json").write_text('{"usd": 0.5}')
    assert total_spent(rel_alias, c, str(results)) == pytest.approx(one + 0.5)


def test_default_spend_log_dirs():
    assert ExperimentConfig().spend_log_dirs == ("logs", "logs_pilot", "logs_smoke")


def test_cached_tokens_are_priced_and_counted():
    from audit_thoughts.costs import billable_input_tokens

    usage = {
        cfg.agent_model: ModelUsage(input_tokens=100_000, output_tokens=0,
                                    input_tokens_cache_read=600_000,
                                    input_tokens_cache_write=300_000),
        cfg.auditor_model: ModelUsage(input_tokens=0, output_tokens=0,
                                      input_tokens_cache_read=1_000_000),
    }
    c = sample_cost(usage, cfg.agent_model, cfg.auditor_model, [], lambda s: 0, cfg)
    assert c.agent_usd == pytest.approx(0.26)
    assert c.auditor_usd == pytest.approx(0.09)
    assert (c.agent_in, c.auditor_in) == (1_000_000, 1_000_000)
    assert billable_input_tokens(usage[cfg.agent_model]) == 1_000_000
    assert billable_input_tokens(ModelUsage(input_tokens=5)) == 5
