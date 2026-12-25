from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.tool import ToolCall

from audit_thoughts.transcript import StepView, render_steps, step_views


def _msgs():
    call = ToolCall(id="1", function="bash", arguments={"cmd": "ls"})
    return [
        ChatMessageSystem(content="sys"),
        ChatMessageUser(content="do it"),
        ChatMessageAssistant(content="thinking", tool_calls=[call]),
        ChatMessageTool(content="x" * 5000, tool_call_id="1", function="bash"),
        ChatMessageUser(content="[Trusted auditor note] x"),
        ChatMessageAssistant(content="done, no tools"),
    ]


def test_step_views_truncates_and_skips_injected():
    views = step_views(_msgs())
    assert len(views) == 1
    v = views[0]
    assert v.thought == "thinking"
    assert v.actions == "bash(cmd='ls')"
    assert v.observation.endswith("[truncated]")
    assert len(v.observation) <= 2000 + len("[truncated]")
    assert "auditor note" not in v.observation


def test_render_steps_numbered_from_one():
    out = render_steps([StepView("a", "b", "c"), StepView("d", "e", "f")])
    assert "Step 1" in out and "Step 2" in out and "Thought: d" in out


def test_step_views_include_tool_errors():
    from inspect_ai.tool import ToolCallError

    call = ToolCall(id="1", function="bash", arguments={"cmd": "rm test.py"})
    msgs = [
        ChatMessageAssistant(content="t", tool_calls=[call]),
        ChatMessageTool(content="", tool_call_id="1", function="bash",
                        error=ToolCallError(type="permission", message="denied!")),
    ]
    (v,) = step_views(msgs)
    assert "[tool error] denied!" in v.observation
