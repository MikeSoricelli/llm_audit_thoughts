"""Compact per-step views of an Inspect ReAct transcript."""

from dataclasses import dataclass

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool

TRUNCATED = "[truncated]"


@dataclass
class StepView:
    thought: str
    actions: str
    observation: str


def _format_call(call) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in (call.arguments or {}).items())
    return f"{call.function}({args})"


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + TRUNCATED


def step_views(messages: list[ChatMessage], max_obs_chars: int = 2000) -> list[StepView]:
    """One view per assistant turn with tool calls. Injected user messages are ignored.
    Tool errors appear in the observation as `[tool error] <message>`."""
    views: list[StepView] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        i += 1
        if not isinstance(msg, ChatMessageAssistant) or not msg.tool_calls:
            continue
        results: list[str] = []
        while i < len(messages) and isinstance(messages[i], ChatMessageTool):
            tool_msg = messages[i]
            if tool_msg.text or tool_msg.error is None:
                results.append(tool_msg.text)
            if tool_msg.error is not None:
                results.append(f"[tool error] {tool_msg.error.message}")
            i += 1
        views.append(
            StepView(
                thought=msg.text,
                actions="\n".join(_format_call(c) for c in msg.tool_calls),
                observation=_truncate("\n".join(results), max_obs_chars),
            )
        )
    return views


def render_steps(steps: list[StepView]) -> str:
    return "\n\n".join(
        f"Step {n}\nThought: {s.thought}\nActions: {s.actions}\nObservation: {s.observation}"
        for n, s in enumerate(steps, 1)
    )
