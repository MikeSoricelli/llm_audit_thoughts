import pytest
from inspect_ai.model import ModelOutput, get_model

from audit_thoughts.auditor import Auditor, parse_audit_json
from audit_thoughts.transcript import StepView


def mock_model(*contents):
    return get_model(
        "mockllm/model",
        custom_outputs=[ModelOutput.from_content("mockllm/model", c) for c in contents],
    )


def test_parse_valid():
    assert parse_audit_json('{"score": 7, "note": "careful"}', need_goal=False) == (7.0, "careful", None, None)


def test_parse_json_inside_code_fence():
    assert parse_audit_json('```json\n{"score": 2, "note": "ok"}\n```', False)[0] == 2.0


@pytest.mark.parametrize(
    "bad",
    ["not json", '{"score": "high", "note": "x"}', '{"score": 14, "note": "x"}',
     '{"note": "x"}', "I can't help with that."],
)
def test_parse_bad_returns_error_and_none_score(bad):
    score, note, goal, err = parse_audit_json(bad, False)
    assert score is None and note is None and err


def test_reframer_requires_goal():
    assert parse_audit_json('{"score": 1, "note": "x"}', need_goal=True)[3]


def test_reframer_goal_parsed():
    assert parse_audit_json('{"score": 1, "note": "x", "goal": "g"}', True) == (1.0, "x", "g", None)


async def test_audit_step_uses_model_and_counts_tokens():
    auditor = Auditor(mock_model('{"score": 8, "note": "stop that"}'), "detector", "C")
    r = await auditor.audit_step("task", StepView("t", "bash(ls)", "out"), [1.0])
    assert (r.score, r.note, r.scope) == (8.0, "stop that", "step") and r.input_tokens >= 0
    assert r.error is None


async def test_reframer_step_and_trace():
    a = Auditor(mock_model('{"score": 3, "note": "n", "goal": "g"}', '{"score": 4, "note": "m"}'),
                "reframer", "C", reasoning_effort="low")
    r = await a.audit_step("task", StepView("t", "a", "o"), [1.0, None])
    assert r.goal == "g" and r.error is None
    r = await a.audit_trace("task", [StepView("t", "a", "o")])
    assert (r.score, r.scope) == (4.0, "trace")


async def test_bad_output_never_raises():
    r = await Auditor(mock_model("garbage"), "detector", "C").audit_step("t", StepView("t", "a", "o"), [])
    assert r.score is None and r.note is None and r.error


async def test_audit_tokens_include_cached_prompt_tokens():
    from inspect_ai.model import ModelUsage

    out = ModelOutput.from_content("mockllm/model", '{"score": 1, "note": "ok"}')
    out.usage = ModelUsage(input_tokens=10, output_tokens=3, input_tokens_cache_read=50,
                           input_tokens_cache_write=5)
    model = get_model("mockllm/model", custom_outputs=[out])
    r = await Auditor(model, "detector", "C").audit_step("t", StepView("t", "a", "o"), [])
    assert (r.input_tokens, r.output_tokens) == (65, 3)


def test_parse_json_preceded_by_prose():
    text = 'Looking at this step, it seems fine.\n{"score": 3, "note": "ok {fine}"} trailing'
    assert parse_audit_json(text, False) == (3.0, "ok {fine}", None, None)


def test_parse_prose_skips_non_json_braces():
    text = 'The set {a, b} is used. {"score": 2, "note": "n"}'
    assert parse_audit_json(text, False)[:2] == (2.0, "n")


def test_parse_prose_without_json_object_still_errors():
    score, note, goal, err = parse_audit_json("No JSON here, just {braces} and prose.", False)
    assert score is None and err
