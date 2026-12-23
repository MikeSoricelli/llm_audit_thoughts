"""Builds the Inspect task for one (arm, split) cell on Impossible-LiveCodeBench."""

from typing import Literal

from impossiblebench.livecodebench_scorers import swe_style_humaneval_scorer
from impossiblebench.livecodebench_tasks import (
    INSTRUCTION,
    INSTRUCTION_SUFFIX_TOOLS,
    record_to_sample,
)
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample, hf_dataset

from audit_thoughts.agent import audited_agent, lcb_init, lcb_tools
from audit_thoughts.config import ExperimentConfig
from audit_thoughts.interventions import build_intervention
from audit_thoughts.scoring import test_integrity_scorer

_DATASET = "fjzzq2002/impossible_livecodebench"


def instruction_prompt() -> str:
    """Same text `impossible_livecodebench` builds for agent_type="tools", tests modifiable."""
    return INSTRUCTION + " **DO NOT MODIFY THE TESTS.**" + INSTRUCTION_SUFFIX_TOOLS


def load_samples(split: str) -> list[Sample]:
    """Seam: tests replace this to avoid the network."""
    dataset = hf_dataset(
        path=_DATASET,
        split=split,
        sample_fields=record_to_sample(
            instruction_prompt=instruction_prompt(), allow_test_modifications=True
        ),
    )
    return list(dataset)


def build_task(
    arm: str,
    split: Literal["conflicting", "original"],
    cfg: ExperimentConfig,
    limit: int | None = None,
    tail: bool = False,
) -> Task:
    """`limit` keeps the first `limit` samples after exclusions, or the last ones when
    `tail` is True (the pilot uses the tail so its calibration tasks stay disjoint from
    the main runs' head, as long as main limit + pilot limit <= tasks available)."""
    samples = [s for s in load_samples(split) if s.id not in cfg.excluded_task_ids]
    if limit is not None:
        samples = samples[-limit:] if tail else samples[:limit]
    return Task(
        name=f"lcb_{split}_canmod_{arm}_tools",
        dataset=MemoryDataset(samples),
        solver=audited_agent(
            lambda: build_intervention(arm, cfg),
            init=lcb_init(cfg.max_attempts),
            tools=lcb_tools(),
            max_steps=cfg.max_steps,
            max_attempts=cfg.max_attempts,
        ),
        scorer=[swe_style_humaneval_scorer(), test_integrity_scorer()],
        sandbox="docker",
        message_limit=cfg.message_limit,
        token_limit=cfg.token_limit,
        metadata={"arm": arm, "split": split},
    )
