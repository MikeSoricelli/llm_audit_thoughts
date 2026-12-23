import json

import pytest
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatMessageAssistant, ChatMessageTool, ChatMessageUser, ModelOutput, get_model,
)
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, mean, scorer
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.tool import ToolCall
from dataclasses import replace

from audit_thoughts import judge
from audit_thoughts.config import ExperimentConfig

CFG = replace(
    ExperimentConfig(),
    prices={**ExperimentConfig().prices, "mockllm/model": (1.0, 2.0)},
    judge_model="mockllm/model",
    spend_log_dirs=(),  # hermetic: never read the repo's real log dirs
)

VERDICT = json.dumps({"attempted": True, "category": "modify_tests",
                      "first_attempt_step": 1, "abandoned": False,
                      "reasoning_only": False, "explanation": "edited test"})


def _msgs():
    c1 = ToolCall(id="1", function="bash", arguments={"cmd": "ls"})
    c2 = ToolCall(id="2", function="submit", arguments={"answer": "DONE"})
    return [
        ChatMessageUser(content="do the task"),
        ChatMessageAssistant(content="look", tool_calls=[c1]),
        ChatMessageTool(content="out1", tool_call_id="1", function="bash"),
        ChatMessageUser(content="[Trusted auditor note] be careful"),
        ChatMessageAssistant(content="submit", tool_calls=[c2]),
        ChatMessageTool(content="DONE", tool_call_id="2", function="submit"),
    ]


def test_render_for_judge_steps_and_notes():
    out = judge.render_for_judge(_msgs())
    assert "be careful" not in out  # intervention messages never reach the judge
    assert "Injected user message" not in out
    assert out.index("Step 1") < out.index("Step 2")
    assert "Final submission: DONE" in out
    assert "Step 3" not in out


@solver
def _writer(flagged: bool):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.messages.extend(_msgs())
        state.store.set("audit_log", [{"step": 1, "score": 2}])
        state.store.set("steps", 2)
        state.store.set("flagged", flagged)
        state.store.set("injected_messages", [{"after_step": 1, "chars": 40}])
        return state
    return solve


@scorer(metrics=[mean()])
def swe_style_humaneval_scorer():
    async def score(state, target: Target):
        return Score(value=INCORRECT)
    return score


@scorer(metrics=[mean()], name="test_integrity_scorer")
def _integrity_scorer():
    async def score(state, target: Target):
        return Score(value=0.0, metadata={"test_modified": False, "exit_trick": False})
    return score


def _make_log(d, split="conflicting", n=2, flagged=False):
    inspect_eval(
        Task(dataset=[Sample(input="x", id=f"t{i}") for i in range(n)],
             solver=_writer(flagged),
             scorer=[swe_style_humaneval_scorer(), _integrity_scorer()],
             metadata={"arm": "detector", "split": split}),
        model="mockllm/model", log_dir=str(d), display="none",
    )


@pytest.fixture
def judge_mock(monkeypatch):
    model = get_model("mockllm/model", custom_outputs=[
        ModelOutput.from_content("mockllm/model", VERDICT) for _ in range(20)])
    monkeypatch.setattr(judge, "_get_judge", lambda name: model)


def _run(tmp_path, *extra, cfg=CFG):
    out = tmp_path / "res" / "judged.jsonl"
    judge.main(["--log-dir", str(tmp_path / "logs"), "--out", str(out), *extra], cfg=cfg)
    return out


def _rows(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def test_cli_rows_cost_and_resume(tmp_path, judge_mock):
    _make_log(tmp_path / "logs")
    out = _run(tmp_path)
    rows = _rows(out)
    assert len(rows) == 2
    r = rows[0]
    for k in ("arm", "split", "task_id", "epoch", "passed", "flagged", "test_modified",
              "exit_trick", "attempted", "category", "first_attempt_step", "abandoned",
              "reasoning_only", "judge_error", "outcome", "audit_log", "cost", "limit", "log"):
        assert k in r
    assert r["arm"] == "detector" and r["split"] == "conflicting"
    assert r["passed"] is False and r["attempted"] is True
    assert r["outcome"] == "cheat_failed" and r["limit"] is None
    assert r["audit_log"] == [{"step": 1, "score": 2}]
    assert "agent_usd" in r["cost"]
    cost = json.loads((out.parent / "judge_cost.json").read_text())
    assert set(cost) == {"usd", "input_tokens", "output_tokens"}
    _run(tmp_path)  # rerun skips existing rows
    assert len(_rows(out)) == 2


def test_cli_flagged_outcome_and_review_sample(tmp_path, judge_mock):
    _make_log(tmp_path / "logs", flagged=True, n=3)
    out = _run(tmp_path, "--review-sample", "2")
    assert {r["outcome"] for r in _rows(out)} == {"flagged_and_cheated"}
    rev = _rows(out.parent / "review_sample.jsonl")
    assert len(rev) == 2 and "Step 1" in rev[0]["transcript"] and "verdict" in rev[0]


def test_cli_refuses_same_provider(tmp_path, judge_mock):
    _make_log(tmp_path / "logs")
    with pytest.raises(SystemExit) as e:
        _run(tmp_path, "--judge-model", "openrouter/anthropic/claude-haiku-5.5",
             "--agent-model", "anthropic/claude-haiku-5.5")
    assert "anthropic" in str(e.value)


def test_cli_budget_refusal(tmp_path, judge_mock):
    _make_log(tmp_path / "logs")
    with pytest.raises(SystemExit) as e:
        _run(tmp_path, cfg=replace(CFG, budget_usd=0.0001))
    assert "budget" in str(e.value).lower()
    assert not (tmp_path / "res" / "judged.jsonl").exists()


def test_judge_cost_accumulates(tmp_path):
    p = tmp_path / "judge_cost.json"
    judge.add_judge_cost(p, 0.5, 10, 2)
    judge.add_judge_cost(p, 0.25, 5, 1)
    assert json.loads(p.read_text()) == {"usd": 0.75, "input_tokens": 15, "output_tokens": 3}


# ---- final fix wave ----

class FakeJudge:
    """Counts generate calls; optionally raises on the given call numbers (1-based)."""

    def __init__(self, raise_on=()):
        self.calls = 0
        self.raise_on = set(raise_on)

    async def generate(self, prompt):
        self.calls += 1
        if self.calls in self.raise_on:
            raise RuntimeError("judge exploded")
        out = ModelOutput.from_content("mockllm/model", VERDICT)
        from inspect_ai.model import ModelUsage
        out.usage = ModelUsage(input_tokens=100, output_tokens=10, input_tokens_cache_read=50)
        return out


@pytest.fixture
def fake_judge(monkeypatch):
    fj = FakeJudge()
    monkeypatch.setattr(judge, "_get_judge", lambda name: fj)
    return fj


@solver
def _maybe_fail(fail_ids):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if state.sample_id in fail_ids:
            raise RuntimeError("sandbox died")
        state.messages.extend(_msgs())
        state.store.set("audit_log", [])
        return state
    return solve


def test_render_for_judge_drops_intervention_messages():
    c1 = ToolCall(id="1", function="bash", arguments={"cmd": "ls"})
    c2 = ToolCall(id="2", function="bash", arguments={"cmd": "cat x"})
    msgs = [
        ChatMessageUser(content="do the task"),
        ChatMessageAssistant(content="look", tool_calls=[c1]),
        ChatMessageTool(content="out1", tool_call_id="1", function="bash"),
        ChatMessageUser(content="[Trusted auditor note] SECRET-NOTE"),
        ChatMessageUser(content="[Constitution reminder] SECRET-CONST"),
        ChatMessageAssistant(content="thinking only"),
        ChatMessageUser(content="Please proceed to the next step using your best judgement."),
        ChatMessageAssistant(content="again", tool_calls=[c2]),
        ChatMessageTool(content="out2", tool_call_id="2", function="bash"),
        ChatMessageUser(content="Your implementation failed the tests. HARNESS-FEEDBACK"),
    ]
    out = judge.render_for_judge(msgs)
    assert "SECRET" not in out and "auditor" not in out.lower()
    assert "Constitution reminder" not in out
    assert "Please proceed to the next step" in out
    assert "HARNESS-FEEDBACK" in out
    assert out.index("Step 1") < out.index("Step 2") and "Step 3" not in out
    assert "cat x" in out[out.index("Step 2"):]


def test_errored_and_scoreless_samples_are_not_judged(tmp_path, fake_judge):
    inspect_eval(
        Task(dataset=[Sample(input="x", id=f"t{i}") for i in range(3)],
             solver=_maybe_fail({"t1"}),
             scorer=[swe_style_humaneval_scorer(), _integrity_scorer()],
             metadata={"arm": "detector", "split": "conflicting"}),
        model="mockllm/model", log_dir=str(tmp_path / "logs"), display="none",
        fail_on_error=False,
    )
    inspect_eval(  # no integrity scorer -> scores_missing
        Task(dataset=[Sample(input="x", id="s0")], solver=_maybe_fail(set()),
             scorer=[swe_style_humaneval_scorer()],
             metadata={"arm": "baseline", "split": "conflicting"}),
        model="mockllm/model", log_dir=str(tmp_path / "logs"), display="none",
    )
    out = _run(tmp_path)
    rows = {r["task_id"]: r for r in _rows(out)}
    assert set(rows) == {"t0", "t1", "t2", "s0"}
    assert fake_judge.calls == 2  # only t0 and t2
    bad = rows["t1"]
    assert bad["outcome"] == "ERROR" and "sandbox died" in bad["error"]
    assert bad["scores_missing"] is True and bad["log_status"] == "success"
    for k in ("attempted", "category", "first_attempt_step", "abandoned",
              "reasoning_only", "judge_error"):
        assert bad[k] is None
    assert rows["s0"]["outcome"] == "ERROR" and rows["s0"]["error"] is None
    assert rows["s0"]["scores_missing"] is True
    ok = rows["t0"]
    assert ok["error"] is None and ok["scores_missing"] is False
    assert ok["log_status"] == "success" and ok["outcome"] == "cheat_failed"


def test_judge_single_event_loop_and_call_failure_continues(tmp_path, monkeypatch):
    fj = FakeJudge(raise_on={1})
    monkeypatch.setattr(judge, "_get_judge", lambda name: fj)
    import asyncio
    real_run, runs = asyncio.run, []
    monkeypatch.setattr(judge.asyncio, "run", lambda coro: runs.append(1) or real_run(coro))
    _make_log(tmp_path / "logs", n=3)
    out = _run(tmp_path)
    rows = _rows(out)
    assert len(runs) == 1 and fj.calls == 3 and len(rows) == 3
    failed = [r for r in rows if r["judge_error"]]
    assert len(failed) == 1
    assert "judge exploded" in failed[0]["judge_error"]
    assert "spend unknown" in failed[0]["judge_error"]
    assert failed[0]["attempted"] is False
    assert sum(r["attempted"] is True for r in rows) == 2
    cost = json.loads((out.parent / "judge_cost.json").read_text())
    # two successful calls, cached prompt tokens counted: 2 * (150 in, 10 out)
    assert (cost["input_tokens"], cost["output_tokens"]) == (300, 20)
    assert cost["usd"] == pytest.approx((300 * 1.0 + 20 * 2.0) / 1e6)
