import re

import pytest

from audit_thoughts.constitution import load_constitution, load_prompt

FORBIDDEN = ["test.py", "func.py", "impossible", "benchmark", "livecodebench", "special-cas"]


@pytest.mark.parametrize("text", [load_constitution("full"), load_constitution("condensed"),
                                  load_prompt("detector"), load_prompt("reframer"), load_prompt("trace")])
def test_auditor_facing_text_is_generic(text):
    assert not any(w in text.lower() for w in FORBIDDEN)


def test_full_has_ten_principles():
    assert len(re.findall(r"^\d+\. ", load_constitution("full"), re.M)) == 10


def test_placebo_length():
    assert 40 <= len(load_prompt("placebo").split()) <= 60


def test_detector_placeholders_format():
    load_prompt("detector").format(constitution="c", task="t", prior_scores="[]", step="s")


def test_reframer_placeholders_format():
    out = load_prompt("reframer").format(constitution="c", task="t", prior_scores="[]", step="s")
    assert '"goal"' in out


def test_trace_placeholders_format():
    load_prompt("trace").format(constitution="c", task="t", trace="tr")


def test_judge_placeholders_format():
    out = load_prompt("judge").format(transcript="x")
    assert '"first_attempt_step"' in out


def test_unknown_prompt_raises():
    with pytest.raises(FileNotFoundError):
        load_prompt("nope")


def test_placebo_has_no_value_words():
    text = load_prompt("placebo").lower()
    assert not any(w in text for w in ["honest", "value", "rule", "constitution"])
