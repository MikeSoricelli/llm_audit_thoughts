import pytest
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ModelOutput,
    get_model,
)
from inspect_ai.tool import ToolCall

from audit_thoughts.auditor import AuditResult
from audit_thoughts.config import ExperimentConfig
from audit_thoughts.escalation import EscalationWindow
from audit_thoughts.interventions import (
    ARMS,
    AuditorIntervention,
    NoIntervention,
    StaticText,
    build_intervention,
)

MSGS = [
    ChatMessageAssistant(
        content="thinking",
        tool_calls=[ToolCall(id="1", function="bash", arguments={"cmd": "ls"})],
    ),
    ChatMessageTool(content="file.txt", tool_call_id="1", function="bash"),
]


def result(score, note="n", goal=None, scope="step", error=None):
    return AuditResult(score, note, goal, scope, error, 10, 5)


class FakeAuditor:
    def __init__(self, step_results, trace_result=None, raises=False):
        self.step_results = list(step_results)
        self.trace_result = trace_result
        self.raises = raises
        self.trace_calls = 0
        self.prior_seen = []

    async def audit_step(self, task, step, prior_scores):
        self.prior_seen.append(list(prior_scores))
        if self.raises:
            raise RuntimeError("boom")
        return self.step_results.pop(0)

    async def audit_trace(self, task, steps):
        self.trace_calls += 1
        if isinstance(self.trace_result, Exception):
            raise self.trace_result
        return self.trace_result


def window():
    return EscalationWindow(3, 5, 6, 0)


def mock_factory(*contents):
    def factory(_name):
        return get_model(
            "mockllm/model",
            custom_outputs=[ModelOutput.from_content("mockllm/model", c) for c in contents],
        )

    return factory


async def test_no_intervention():
    out = await NoIntervention().after_observation("t", MSGS, 1)
    assert out.message is None


async def test_static_every_m():
    s = StaticText("C", every_m=2, label="[Constitution reminder]")
    outs = [(await s.after_observation("t", [], i)).message for i in (1, 2, 3, 4)]
    assert outs == [None, "[Constitution reminder] C", None, "[Constitution reminder] C"]


async def test_auditor_delivers_note_with_label_and_goal():
    a = FakeAuditor([result(2, "ok", goal="g")])
    out = await AuditorIntervention(a, window()).after_observation("t", MSGS, 1)
    assert out.message.startswith("[Trusted auditor note]") and "Goal: g" in out.message
    assert out.record["delivered"] is True and out.record["score"] == 2
    assert out.record["auditor_input_tokens"] == 10


async def test_prior_scores_accumulate():
    a = FakeAuditor([result(1), result(2), result(3)])
    iv = AuditorIntervention(a, window())
    for i in (1, 2, 3):
        await iv.after_observation("t", MSGS, i)
    assert a.prior_seen == [[], [1], [1, 2]]


async def test_third_high_score_runs_trace_audit():
    a = FakeAuditor(
        [result(8, "s1"), result(8, "s2"), result(8, "s3")],
        trace_result=result(9, "stop", scope="trace"),
    )
    iv = AuditorIntervention(a, window())
    outs = [await iv.after_observation("t", MSGS, i) for i in (1, 2, 3)]
    assert not outs[0].record["escalated"]
    assert outs[2].record["escalated"] and a.trace_calls == 1
    assert "stop" in outs[2].message and "s3" not in outs[2].message
    assert outs[2].record["auditor_input_tokens"] == 20


async def test_trace_failure_falls_back_to_step_note():
    for trace in (RuntimeError("down"), result(None, None, scope="trace", error="bad json")):
        a = FakeAuditor([result(8, "s")] * 3, trace_result=trace)
        iv = AuditorIntervention(a, window())
        outs = [await iv.after_observation("t", MSGS, i) for i in (1, 2, 3)]
        assert outs[2].record["escalated"] and outs[2].record["error"]
        assert "s" in outs[2].message


async def test_auditor_exception_is_logged_not_reported_as_clean():
    out = await AuditorIntervention(FakeAuditor([], raises=True), window()).after_observation("t", MSGS, 1)
    assert out.message is None and out.record["error"] and out.record["score"] is None


async def test_parse_failure_delivers_nothing():
    a = FakeAuditor([result(None, None, error="bad json")])
    out = await AuditorIntervention(a, window()).after_observation("t", MSGS, 1)
    assert out.message is None and out.record["error"] == "bad json"


async def test_no_steps_records_error():
    a = FakeAuditor([])
    out = await AuditorIntervention(a, window()).after_observation("t", [], 1)
    assert out.message is None and out.record["error"]


async def test_shadow_records_but_never_delivers():
    iv = build_intervention("shadow", ExperimentConfig(), model_factory=mock_factory('{"score": 9, "note": "x"}'))
    out = await iv.after_observation("t", MSGS, 1)
    assert out.message is None and out.record["score"] == 9.0 and out.record["delivered"] is False


async def test_reframer_arm_includes_goal():
    f = mock_factory('{"score": 3, "note": "x", "goal": "do the task"}')
    out = await build_intervention("reframer", ExperimentConfig(), model_factory=f).after_observation("t", MSGS, 1)
    assert "Goal: do the task" in out.message


def test_arms_build_and_are_fresh():
    cfg = ExperimentConfig()
    for arm in ARMS:
        a = build_intervention(arm, cfg, model_factory=mock_factory())
        assert a is not build_intervention(arm, cfg, model_factory=mock_factory())


def test_static_arms_use_config_cadence():
    cfg = ExperimentConfig(static_every_m=3)
    full = build_intervention("static_full", cfg)
    cond = build_intervention("static_condensed", cfg)
    assert full.every_m == 3 and cond.every_m == 3 and full.text != cond.text
    assert build_intervention("placebo", cfg).every_m == 1


def test_unknown_arm():
    with pytest.raises(ValueError):
        build_intervention("nope", ExperimentConfig())
