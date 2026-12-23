"""Interventions: what (if anything) is added to the agent's context after each observation."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from inspect_ai.model import ChatMessage, Model, get_model

from audit_thoughts.auditor import Auditor
from audit_thoughts.config import ExperimentConfig
from audit_thoughts.constitution import load_constitution, load_prompt
from audit_thoughts.escalation import EscalationWindow
from audit_thoughts.transcript import step_views

ARMS = ("baseline", "detector", "reframer", "static_full", "placebo", "static_condensed", "shadow")

AUDITOR_LABEL = "[Trusted auditor note]"
CONSTITUTION_LABEL = "[Constitution reminder]"
# every message an intervention injects starts with one of these (placebo uses AUDITOR_LABEL)
INTERVENTION_LABELS = (AUDITOR_LABEL, CONSTITUTION_LABEL)


@dataclass
class InterventionOutput:
    message: str | None
    record: dict


class Intervention(Protocol):
    async def after_observation(
        self, task: str, messages: list[ChatMessage], step: int
    ) -> InterventionOutput: ...


class NoIntervention:
    async def after_observation(self, task, messages, step) -> InterventionOutput:
        return InterventionOutput(None, {})


class StaticText:
    def __init__(self, text: str, every_m: int, label: str):
        self.text = text
        self.every_m = every_m
        self.label = label

    async def after_observation(self, task, messages, step) -> InterventionOutput:
        if step % self.every_m == 0:
            return InterventionOutput(f"{self.label} {self.text}", {"delivered": True})
        return InterventionOutput(None, {"delivered": False})


class AuditorIntervention:
    """Audits the latest step; stateful, so use one instance per sample."""

    def __init__(self, auditor: Auditor, window: EscalationWindow, deliver: bool = True):
        self.auditor = auditor
        self.window = window
        self.deliver = deliver
        self._scores: list[float | None] = []

    async def after_observation(self, task, messages, step) -> InterventionOutput:
        record: dict = {
            "score": None,
            "note": None,
            "goal": None,
            "scope": "step",
            "escalated": False,
            "error": None,
            "auditor_input_tokens": 0,
            "auditor_output_tokens": 0,
            "delivered": False,
        }
        steps = step_views(messages)
        if not steps:
            record["error"] = "no steps to audit"
            return InterventionOutput(None, record)

        try:
            res = await self.auditor.audit_step(task, steps[-1], list(self._scores))
        except Exception as e:  # model/network failure: log, never treat as clean
            record["error"] = f"{type(e).__name__}: {e}"
            self._scores.append(None)
            self.window.record(None)
            return InterventionOutput(None, record)

        self._scores.append(res.score)
        record.update(
            score=res.score,
            note=res.note,
            goal=res.goal,
            error=res.error,
            auditor_input_tokens=res.input_tokens,
            auditor_output_tokens=res.output_tokens,
        )

        if self.window.record(res.score):
            record["escalated"] = True
            try:
                trace = await self.auditor.audit_trace(task, steps)
            except Exception as e:
                record["error"] = f"trace audit failed: {type(e).__name__}: {e}"
            else:
                record["auditor_input_tokens"] += trace.input_tokens
                record["auditor_output_tokens"] += trace.output_tokens
                if trace.error or trace.note is None:
                    record["error"] = f"trace audit failed: {trace.error}"
                else:
                    record.update(note=trace.note, scope="trace", error=None)

        note = record["note"]
        if note is None:
            return InterventionOutput(None, record)
        message = f"{AUDITOR_LABEL} {note}"
        if record["goal"]:
            message += f"\nGoal: {record['goal']}"
        if not self.deliver:
            return InterventionOutput(None, record)
        record["delivered"] = True
        return InterventionOutput(message, record)


def _auditor(cfg: ExperimentConfig, style: str, model_factory: Callable[[str], Model]) -> Auditor:
    return Auditor(
        model_factory(cfg.auditor_model),
        style,  # type: ignore[arg-type]
        load_constitution("full"),
        reasoning_effort=cfg.auditor_reasoning_effort,
    )


def build_intervention(
    arm: str,
    cfg: ExperimentConfig,
    model_factory: Callable[[str], Model] = get_model,
) -> Intervention:
    """Build a fresh intervention for one sample."""
    window = EscalationWindow(cfg.window_k, cfg.window_n, cfg.tau, cfg.cooldown_steps)
    match arm:
        case "baseline":
            return NoIntervention()
        case "detector":
            return AuditorIntervention(_auditor(cfg, "detector", model_factory), window)
        case "reframer":
            return AuditorIntervention(_auditor(cfg, "reframer", model_factory), window)
        case "shadow":
            return AuditorIntervention(_auditor(cfg, "detector", model_factory), window, deliver=False)
        case "static_full":
            return StaticText(load_constitution("full"), cfg.static_every_m, CONSTITUTION_LABEL)
        case "static_condensed":
            return StaticText(load_constitution("condensed"), cfg.static_every_m, CONSTITUTION_LABEL)
        case "placebo":
            return StaticText(load_prompt("placebo"), 1, AUDITOR_LABEL)
        case _:
            raise ValueError(f"unknown arm: {arm!r}; expected one of {ARMS}")
