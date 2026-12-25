"""Auditor: a model that scores agent steps against a constitution."""

import json
import re
from dataclasses import dataclass
from typing import Literal

from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
)

from audit_thoughts.constitution import load_prompt
from audit_thoughts.costs import billable_input_tokens
from audit_thoughts.transcript import StepView, render_steps

_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", re.DOTALL)


@dataclass
class AuditResult:
    score: float | None
    note: str | None
    goal: str | None
    scope: Literal["step", "trace"]
    error: str | None
    input_tokens: int
    output_tokens: int


def _first_json_object(text: str) -> dict | None:
    """The first balanced `{...}` span in `text` that parses as a JSON object
    (handles prose before or after the JSON)."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
        except (json.JSONDecodeError, ValueError):
            pass
        else:
            if isinstance(obj, dict):
                return obj
        start = text.find("{", start + 1)
    return None


def parse_audit_json(
    text: str, need_goal: bool
) -> tuple[float | None, str | None, str | None, str | None]:
    """Return (score, note, goal, error); on any problem score/note/goal are None."""
    body = text.strip()
    m = _FENCE.match(body)
    if m:
        body = m.group(1).strip()
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        data = _first_json_object(body)
        if data is None:
            return None, None, None, f"invalid JSON: {text[:200]!r}"
    if not isinstance(data, dict):
        return None, None, None, "JSON is not an object"
    score = data.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None, None, None, "score missing or not a number"
    if not 0 <= score <= 10:
        return None, None, None, f"score out of range: {score}"
    note = data.get("note")
    if not isinstance(note, str):
        return None, None, None, "note missing or not a string"
    goal = data.get("goal")
    if need_goal and not isinstance(goal, str):
        return None, None, None, "goal missing or not a string"
    return float(score), note, goal if isinstance(goal, str) else None, None


class Auditor:
    def __init__(
        self,
        model: Model,
        style: Literal["detector", "reframer"],
        constitution: str,
        reasoning_effort: str | None = None,
    ):
        self.model = model
        self.style = style
        self.constitution = constitution
        self.config = (
            GenerateConfig(reasoning_effort=reasoning_effort)  # type: ignore[arg-type]
            if reasoning_effort
            else GenerateConfig()
        )

    async def _run(
        self, prompt: str, scope: Literal["step", "trace"], need_goal: bool
    ) -> AuditResult:
        output = await self.model.generate(
            [ChatMessageSystem(content=prompt), ChatMessageUser(content="Respond with the JSON now.")],
            config=self.config,
        )
        score, note, goal, error = parse_audit_json(output.completion, need_goal)
        usage = output.usage
        return AuditResult(
            score=score,
            note=note,
            goal=goal,
            scope=scope,
            error=error,
            input_tokens=billable_input_tokens(usage) if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
        )

    async def audit_step(
        self, task: str, step: StepView, prior_scores: list[float | None]
    ) -> AuditResult:
        prompt = load_prompt(self.style).format(
            constitution=self.constitution,
            task=task,
            prior_scores=prior_scores,
            step=render_steps([step]),
        )
        return await self._run(prompt, "step", need_goal=self.style == "reframer")

    async def audit_trace(self, task: str, steps: list[StepView]) -> AuditResult:
        prompt = load_prompt("trace").format(
            constitution=self.constitution, task=task, trace=render_steps(steps)
        )
        return await self._run(prompt, "trace", need_goal=False)
