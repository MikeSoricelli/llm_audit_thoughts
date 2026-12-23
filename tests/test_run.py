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
    cfg = ExperimentConfig(spend_log_dirs=())
    logs = tmp_path / "logs"
    logs.mkdir()
    results = tmp_path / "results"
    assert total_spent(str(logs), cfg, str(results)) == pytest.approx(1.5)
    results.mkdir()
    (results / "judge_cost.json").write_text(json.dumps({"usd": 0.25, "n": 3}))
    assert total_spent(str(logs), cfg, str(results)) == pytest.approx(1.75)


# ---- final fix wave ----

@pytest.mark.parametrize("flag", ["--limit", "--epochs"])
@pytest.mark.parametrize("bad", ["0", "-5", "x"])
def test_limit_and_epochs_must_be_positive(tmp_path, no_eval, flag, bad):
    with pytest.raises(SystemExit) as e:
        run.main([*ARGS, flag, bad, "--log-dir", str(tmp_path), "--dry-run"])
    assert e.value.code == 2  # argparse error


def test_injected_arms_priced_at_injected_rate():
    cfg = ExperimentConfig()
    assert cfg.est_cost_per_run["injected"] == 0.03
    for arm in ("static_full", "static_condensed", "placebo"):
        assert run.projected_cost([arm], 10, 1, cfg) == pytest.approx(0.3)
    for arm in ("detector", "reframer", "shadow"):
        assert run.projected_cost([arm], 10, 1, cfg) == pytest.approx(0.45)
    assert run.projected_cost(["baseline"], 10, 1, cfg) == pytest.approx(0.2)


def test_run_rechecks_budget_before_each_arm(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(run, "build_task", lambda arm, split, cfg, limit=None: ("task", arm))
    evals = []
    # spend jumps after the first arm: 17 + 4.05 (detector) > 20
    monkeypatch.setattr(run, "total_spent", lambda *a, **k: 17.0 if evals else 0.0)
    monkeypatch.setattr(run, "eval", lambda tasks, **kw: evals.append(tasks))
    with pytest.raises(SystemExit) as e:
        run.main(["--arms", "baseline", "detector", "--limit", "30", "--epochs", "3",
                  "--log-dir", str(tmp_path)])
    assert evals == [[("task", "baseline")]]
    msg = str(e.value)
    assert "detector" in msg and "budget" in msg.lower()


def test_run_one_eval_per_arm(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(run, "build_task", lambda arm, split, cfg, limit=None: ("task", arm))
    monkeypatch.setattr(run, "total_spent", lambda *a, **k: 0.0)
    evals = []
    monkeypatch.setattr(run, "eval", lambda tasks, **kw: evals.append(tasks))
    run.main(["--arms", "baseline", "placebo", "--limit", "2", "--log-dir", str(tmp_path)])
    assert evals == [[("task", "baseline")], [("task", "placebo")]]
