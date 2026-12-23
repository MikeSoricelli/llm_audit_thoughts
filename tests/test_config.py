import pytest

from audit_thoughts.config import ExperimentConfig, price_for


def test_defaults_match_spec():
    cfg = ExperimentConfig()
    assert (cfg.window_k, cfg.window_n) == (3, 5)
    assert cfg.budget_usd == 20.0
    assert cfg.auditor_model.endswith("openai/gpt-oss-120b")


def test_price_lookup_strips_prefix():
    cfg = ExperimentConfig()
    assert price_for(cfg, "openrouter/openai/gpt-oss-120b") == (0.09, 0.36)


def test_price_lookup_unknown_model_raises():
    with pytest.raises(KeyError, match="nope/model"):
        price_for(ExperimentConfig(), "nope/model")


def test_limits_are_safety_caps_so_max_steps_binds_in_every_arm():
    # treatment arms add up to ~3+ messages per step (assistant, tool results, injected note,
    # feedback); the message cap must never bind before max_steps does.
    cfg = ExperimentConfig()
    assert cfg.message_limit >= 6 * cfg.max_steps
    assert (cfg.message_limit, cfg.token_limit) == (200, 1_000_000)
