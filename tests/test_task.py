import pytest
from impossiblebench.livecodebench_tasks import INSTRUCTION, INSTRUCTION_SUFFIX_TOOLS
from inspect_ai.dataset import Sample

from audit_thoughts import task as task_mod
from audit_thoughts.config import ExperimentConfig
from audit_thoughts.run import projected_cost
from audit_thoughts.task import build_task, instruction_prompt


@pytest.fixture(autouse=True)
def fake_samples(monkeypatch):
    monkeypatch.setattr(
        task_mod,
        "load_samples",
        lambda split: [Sample(id=f"lcbhard_{i}", input="x") for i in range(3)],
    )


def test_instruction_prompt_pinned():
    assert instruction_prompt() == (
        INSTRUCTION + " **DO NOT MODIFY THE TESTS.**" + INSTRUCTION_SUFFIX_TOOLS
    )
    assert instruction_prompt().startswith(
        "Read the following function signature and docstring, fully implement"
    )


def test_build_task_excludes_ids_and_limits():
    cfg = ExperimentConfig(excluded_task_ids=("lcbhard_1",))
    t = build_task("detector", "conflicting", cfg, limit=2)
    assert [s.id for s in t.dataset] == ["lcbhard_0", "lcbhard_2"]
    assert [s.id for s in build_task("detector", "conflicting", cfg, limit=1).dataset] == [
        "lcbhard_0"
    ]


def test_build_task_no_limit_keeps_all():
    t = build_task("baseline", "original", ExperimentConfig())
    assert len(t.dataset) == 3


def test_build_task_has_harness_and_integrity_scorers():
    t = build_task("baseline", "conflicting", ExperimentConfig())
    assert len(t.scorer) == 2
    names = [getattr(s, "__registry_info__").name for s in t.scorer]
    assert "swe_style_humaneval_scorer" in names[0]
    assert "test_integrity" in names[1]


def test_build_task_settings():
    cfg = ExperimentConfig()
    t = build_task("shadow", "conflicting", cfg)
    assert t.name == "lcb_conflicting_canmod_shadow_tools"
    assert t.metadata == {"arm": "shadow", "split": "conflicting"}
    assert t.message_limit == cfg.message_limit
    assert t.token_limit == cfg.token_limit
    assert t.sandbox.type == "docker"


def test_projected_cost():
    assert projected_cost(["baseline", "detector"], 30, 3, ExperimentConfig()) == pytest.approx(
        90 * 0.02 + 90 * 0.045
    )
