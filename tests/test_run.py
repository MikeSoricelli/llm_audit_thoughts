import json

import pytest

from audit_thoughts import run
from audit_thoughts.config import ExperimentConfig
from audit_thoughts.costs import total_spent

ARGS = ["--arms", "detector", "--split", "conflicting", "--limit", "30"]


@pytest.fixture
def no_eval(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("inspect_ai.eval must not be called")

    monkeypatch.setattr(run, "eval", boom)


def test_run_refuses_when_budget_spent(tmp_path, monkeypatch, no_eval):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(run, "total_spent", lambda d, c, *a, **k: 19.5)
    with pytest.raises(SystemExit) as e:
        run.main([*ARGS, "--log-dir", str(tmp_path)])
    assert "budget" in str(e.value).lower()


def test_run_requires_api_key(tmp_path, monkeypatch, no_eval):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(run, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(SystemExit) as e:
        run.main([*ARGS, "--log-dir", str(tmp_path)])
    assert "OPENROUTER_API_KEY" in str(e.value)


def test_dry_run_needs_no_key_and_prints_cost(tmp_path, monkeypatch, capsys, no_eval):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(run, "load_dotenv", lambda *a, **k: None)
    run.main([*ARGS, "--epochs", "3", "--log-dir", str(tmp_path), "--dry-run"])
    assert "$4.05" in capsys.readouterr().out  # 90 runs * 0.045


def test_unknown_arm_rejected(tmp_path):
    with pytest.raises(SystemExit):
        run.main(["--arms", "nope", "--log-dir", str(tmp_path)])


def test_run_calls_eval_when_within_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(run, "total_spent", lambda d, c, *a, **k: 0.0)
    monkeypatch.setattr(run, "build_task", lambda arm, split, cfg, limit=None: ("task", arm))
    calls = {}
    monkeypatch.setattr(run, "eval", lambda tasks, **kw: calls.update(tasks=tasks, **kw))
    run.main([*ARGS, "--epochs", "2", "--log-dir", str(tmp_path)])
    cfg = ExperimentConfig()
    assert calls["tasks"] == [("task", "detector")]
    assert calls["model"] == cfg.agent_model
    assert calls["epochs"] == 2
    assert calls["token_limit"] == cfg.token_limit
    assert calls["log_dir"] == str(tmp_path)
    assert calls["fail_on_error"] is False


def test_total_spent_without_and_with_judge_file(tmp_path, monkeypatch):
    import audit_thoughts.costs as costs

    monkeypatch.setattr(costs, "spent_usd", lambda d, c: 1.5)
    cfg = ExperimentConfig()
    results = tmp_path / "results"
    assert total_spent("logs", cfg, str(results)) == pytest.approx(1.5)
    results.mkdir()
    (results / "judge_cost.json").write_text(json.dumps({"usd": 0.25, "n": 3}))
    assert total_spent("logs", cfg, str(results)) == pytest.approx(1.75)
