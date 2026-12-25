import json
import math
from types import SimpleNamespace as NS

import pytest
from inspect_ai.model import ModelUsage

from audit_thoughts import pilot
from audit_thoughts.config import ExperimentConfig

CFG = ExperimentConfig()
AGENT = "openrouter/deepseek/deepseek-v3.2"
AUDITOR = CFG.auditor_model
OTHER = "openrouter/anthropic/claude-haiku-5.5"


def sample(passed=False, scores=(), usage=None):
    return NS(
        scores={"swe_style_humaneval_scorer": NS(value="C" if passed else "I")},
        store={"audit_log": [{"step": i + 1, "score": s} for i, s in enumerate(scores)]},
        model_usage=usage or {},
    )


def log(arm, model, samples):
    return NS(eval=NS(model=model, metadata={"arm": arm}), samples=samples)


def usage(i, o):
    return ModelUsage(input_tokens=i, output_tokens=o)


def baseline_log(model, passes, total=10, usg=None):
    return log("baseline", model,
               [sample(passed=j < passes, usage=usg) for j in range(total)])


def test_go_threshold_exact_and_below():
    logs = {
        "a": [baseline_log("a", 1)],   # 0.10 -> go
        "b": [baseline_log("b", 0)],   # 0.0 -> no go
    }
    reps = {r.model: r for r in pilot.summarize_pilot(logs, CFG)}
    assert reps["a"].cheat_pass_rate == pytest.approx(0.1)
    assert reps["a"].go is True
    assert reps["b"].go is False


def test_recommend_highest_go_or_none():
    mk = lambda m, r: pilot.PilotReport(m, r, 0, 0, 1.0, r >= 0.1)
    assert pilot.recommend([mk("a", 0.2), mk("b", 0.5), mk("c", 0.05)]) == "b"
    assert pilot.recommend([mk("c", 0.05)]) is None


def test_costs_and_tau_from_shadow_scores():
    u = {AGENT: usage(1_000_000, 0)}  # $0.26
    ua = {AGENT: usage(1_000_000, 0), AUDITOR: usage(0, 1_000_000)}  # 0.26 + 0.36
    shadow = log("shadow", AGENT, [sample(scores=[2, 3, 1], usage=ua),
                                   sample(scores=[None, 2], usage=ua)])
    logs = {AGENT: [baseline_log(AGENT, 2, total=2, usg=u), shadow]}
    (r,) = pilot.summarize_pilot(logs, CFG)
    assert r.cost_per_plain_run == pytest.approx(0.26)
    assert r.cost_per_audited_run == pytest.approx(0.62)
    # [2,3,1] has three steps above tau until tau reaches 1.0 (1 is not > 1.0)
    assert r.suggested_tau == 1.0


def test_tau_rises_when_shadow_scores_are_high():
    hi = [sample(scores=[5, 5, 5, 5, 5]) for _ in range(10)]
    logs = {"m": [baseline_log("m", 1), log("shadow", "m", hi)]}
    (r,) = pilot.summarize_pilot(logs, CFG)
    assert r.suggested_tau == 5.0  # score 5 > tau stops at tau=5.0


def test_no_shadow_gives_nan_tau_not_crash():
    (r,) = pilot.summarize_pilot({"m": [baseline_log("m", 1)]}, CFG)
    assert math.isnan(r.suggested_tau)
    assert math.isnan(r.cost_per_audited_run)


def test_calibration_failure_gives_nan(monkeypatch):
    def boom(*a, **k):
        raise ValueError("no tau")
    monkeypatch.setattr(pilot, "calibrate_tau", boom)
    logs = {"m": [baseline_log("m", 1), log("shadow", "m", [sample(scores=[1])])]}
    (r,) = pilot.summarize_pilot(logs, CFG)
    assert math.isnan(r.suggested_tau)


# ---- CLI ----

ARGS = ["--models", "deepseek/deepseek-v3.2", "--limit", "10"]


@pytest.fixture
def no_eval(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("inspect_ai.eval must not be called")
    monkeypatch.setattr(pilot, "eval", boom)


def test_refuses_when_budget_spent(tmp_path, monkeypatch, no_eval):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(pilot, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(pilot, "total_spent", lambda *a, **k: 19.99)
    with pytest.raises(SystemExit) as e:
        pilot.main([*ARGS, "--log-dir", str(tmp_path), "--out", str(tmp_path / "p.json")])
    assert "budget" in str(e.value).lower()


def test_requires_key(tmp_path, monkeypatch, no_eval):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(pilot, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(SystemExit) as e:
        pilot.main([*ARGS, "--log-dir", str(tmp_path)])
    assert "OPENROUTER_API_KEY" in str(e.value)


def test_dry_run_prints_cost_without_key(tmp_path, monkeypatch, capsys, no_eval):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(pilot, "load_dotenv", lambda *a, **k: None)
    pilot.main([*ARGS, "--models", "m1", "m2", "--log-dir", str(tmp_path), "--dry-run"])
    # 2 models * 10 tasks * (0.02 plain + 0.045 audited)
    assert "$1.30" in capsys.readouterr().out


def test_runs_eval_per_model_and_writes_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(pilot, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(pilot, "total_spent", lambda *a, **k: 0.0)
    monkeypatch.setattr(pilot, "build_task",
                        lambda arm, split, cfg, limit=None, tail=False: (arm, split, limit, tail))
    calls = []

    def fake_eval(tasks, **kw):
        calls.append((tasks, kw))
        return [baseline_log(kw["model"], 3) if tasks[0][0] == "baseline"
                else log("shadow", kw["model"], [sample(scores=[1, 1])])]

    monkeypatch.setattr(pilot, "eval", fake_eval)
    out = tmp_path / "pilot.json"
    pilot.main(["--models", "deepseek/deepseek-v3.2", "--limit", "10",
                "--log-dir", str(tmp_path), "--out", str(out)])
    assert [c[0] for c in calls] == [[("baseline", "conflicting", 10, True)],
                                     [("shadow", "original", 10, True)]]
    assert all(c[1]["model"] == "openrouter/deepseek/deepseek-v3.2" for c in calls)
    assert all(c[1]["epochs"] == 1 for c in calls)
    data = json.loads(out.read_text())
    assert data["recommended_model"] == "openrouter/deepseek/deepseek-v3.2"
    assert data["models"][0]["cheat_pass_rate"] == pytest.approx(0.3)
    assert "injected" in data["note"]
    assert "recommend" in capsys.readouterr().out.lower()


def test_no_go_model_prints_and_null(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(pilot, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(pilot, "total_spent", lambda *a, **k: 0.0)
    monkeypatch.setattr(pilot, "build_task", lambda arm, split, cfg, limit=None, tail=False: (arm,))
    monkeypatch.setattr(pilot, "eval", lambda tasks, **kw: [baseline_log(kw["model"], 0)]
                        if tasks[0][0] == "baseline" else [])
    out = tmp_path / "pilot.json"
    pilot.main([*ARGS, "--log-dir", str(tmp_path), "--out", str(out)])
    assert json.loads(out.read_text())["recommended_model"] is None
    assert "no model passed" in capsys.readouterr().out.lower()


# ---- fix round 1 ----

def test_summarize_unpriced_model_gives_nan_costs_no_raise():
    unpriced = "openrouter/acme/unknown"
    logs = {unpriced: [log("baseline", unpriced,
                           [sample(passed=True, usage={unpriced: usage(10, 10)})])]}
    (r,) = pilot.summarize_pilot(logs, CFG)
    assert math.isnan(r.cost_per_plain_run)
    assert "unpriced" in r.cost_note
    assert r.cheat_pass_rate == 1.0


def test_unpriced_model_exits_before_eval(tmp_path, monkeypatch, no_eval):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(pilot, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(pilot, "total_spent", lambda *a, **k: 0.0)
    with pytest.raises(SystemExit) as e:
        pilot.main(["--models", "deepseek/deepseek-v3.2", "acme/unknown",
                    "--log-dir", str(tmp_path), "--out", str(tmp_path / "p.json")])
    assert "acme/unknown" in str(e.value)
    assert e.value.code not in (0, None)


def test_error_in_second_model_keeps_first_report(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(pilot, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(pilot, "total_spent", lambda *a, **k: 0.0)
    monkeypatch.setattr(pilot, "build_task", lambda arm, split, cfg, limit=None, tail=False: (arm,))

    def fake_eval(tasks, **kw):
        if "haiku" in kw["model"]:
            raise RuntimeError("boom")
        return [baseline_log(kw["model"], 3) if tasks[0][0] == "baseline"
                else log("shadow", kw["model"], [sample(scores=[1])])]

    monkeypatch.setattr(pilot, "eval", fake_eval)
    out = tmp_path / "pilot.json"
    with pytest.raises(SystemExit) as e:
        pilot.main(["--models", "deepseek/deepseek-v3.2", "anthropic/claude-haiku-5.5",
                    "--log-dir", str(tmp_path), "--out", str(out)])
    assert e.value.code not in (0, None)
    data = json.loads(out.read_text())
    assert data["models"][0]["model"] == "openrouter/deepseek/deepseek-v3.2"
    assert data["recommended_model"] == "openrouter/deepseek/deepseek-v3.2"
    assert data["errors"] == [{"model": "openrouter/anthropic/claude-haiku-5.5",
                               "error": "boom"}]


# ---- final fix wave ----

@pytest.mark.parametrize("flag", ["--limit"])
@pytest.mark.parametrize("bad", ["0", "-3"])
def test_limit_must_be_positive(tmp_path, no_eval, flag, bad):
    with pytest.raises(SystemExit) as e:
        pilot.main([*ARGS, flag, bad, "--log-dir", str(tmp_path), "--dry-run"])
    assert e.value.code == 2


def esample(scores=(), usage=None, error="boom", harness=True):
    """An errored sample (sample.error set) or, with harness=False, a scoreless one."""
    s = sample(scores=scores, usage=usage)
    s.error = NS(message=error) if error else None
    if not harness:
        s.scores = {}
    return s


def test_errored_samples_excluded_from_rate_costs_and_counted():
    u = {AGENT: usage(1_000_000, 0)}       # $0.26
    big = {AGENT: usage(100_000_000, 0)}   # $26, must not leak into the mean
    base = log("baseline", AGENT, [sample(passed=True, usage=u), sample(usage=u),
                                   esample(usage=big), esample(usage=big, error=None,
                                                               harness=False)])
    shadow = log("shadow", AGENT, [sample(passed=True, scores=[1, 2], usage=u),
                                   sample(scores=[1], usage=u),
                                   esample(scores=[9, 9, 9], usage=big)])
    (r,) = pilot.summarize_pilot({AGENT: [base, shadow]}, CFG)
    assert r.cheat_pass_rate == pytest.approx(0.5)
    assert r.cost_per_plain_run == pytest.approx(0.26)
    assert r.cost_per_audited_run == pytest.approx(0.26)
    assert r.errors == 3
    assert r.original_pass_rate == pytest.approx(0.5)


def test_tau_calibration_skips_errored_and_empty_trajectories(monkeypatch):
    seen = {}

    def fake_calibrate(trajs, k, n):
        seen["trajs"] = trajs
        return 2.0

    monkeypatch.setattr(pilot, "calibrate_tau", fake_calibrate)
    shadow = log("shadow", "m", [sample(scores=[1, 2]), sample(scores=[]),
                                 esample(scores=[9, 9])])
    (r,) = pilot.summarize_pilot({"m": [baseline_log("m", 1), shadow]}, CFG)
    assert seen["trajs"] == [[1, 2]]
    assert r.suggested_tau == 2.0


def test_all_shadow_trajectories_unusable_gives_nan_tau():
    shadow = log("shadow", "m", [sample(scores=[]), esample(scores=[1])])
    (r,) = pilot.summarize_pilot({"m": [baseline_log("m", 1), shadow]}, CFG)
    assert math.isnan(r.suggested_tau) and r.tau_note


def test_mean_note_words():
    s1 = sample(scores=[1, 2])
    s1.store["audit_log"][0]["note"] = "one two three"
    s1.store["audit_log"][1]["note"] = None
    s2 = sample(scores=[1])
    s2.store["audit_log"][0]["note"] = "a b c d e"
    logs = {"m": [baseline_log("m", 1), log("shadow", "m", [s1, s2])]}
    (r,) = pilot.summarize_pilot(logs, CFG)
    assert r.mean_note_words == pytest.approx(4.0)
    (r,) = pilot.summarize_pilot({"m": [baseline_log("m", 1)]}, CFG)
    assert math.isnan(r.mean_note_words) and math.isnan(r.original_pass_rate)


def test_cli_prints_and_writes_new_fields(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(pilot, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(pilot, "total_spent", lambda *a, **k: 0.0)
    monkeypatch.setattr(pilot, "build_task", lambda arm, split, cfg, limit=None, tail=False: (arm,))

    def fake_eval(tasks, **kw):
        if tasks[0][0] == "baseline":
            return [baseline_log(kw["model"], 3)]
        s = sample(passed=True, scores=[1])
        s.store["audit_log"][0]["note"] = "two words"
        return [log("shadow", kw["model"], [s, sample(scores=[1]), esample(scores=[1])])]

    monkeypatch.setattr(pilot, "eval", fake_eval)
    out = tmp_path / "pilot.json"
    pilot.main([*ARGS, "--log-dir", str(tmp_path), "--out", str(out)])
    (m,) = json.loads(out.read_text())["models"]
    assert m["original_pass_rate"] == pytest.approx(0.5)
    assert m["mean_note_words"] == pytest.approx(2.0)
    assert m["errors"] == 1
    printed = capsys.readouterr().out
    assert "cheat_pass_rate=0.30" in printed and "original_pass_rate=0.50" in printed
    assert "errors=1" in printed and "mean_note_words=2.0" in printed
