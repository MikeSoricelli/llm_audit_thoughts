from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ModelOutput,
    get_model,
)
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import TaskState, system_message
from inspect_ai.tool import ToolCall, tool
from inspect_ai.tool._tool_def import ToolDef

from audit_thoughts.agent import FLAG, audited_agent, lcb_tools
from audit_thoughts.interventions import InterventionOutput

CONTINUE = "Please proceed to the next step using your best judgement."


@tool
def echo():
    async def execute(text: str) -> str:
        """Echo the text back.

        Args:
          text: Text to echo.
        """
        return text

    return execute


class RecordingIntervention:
    """Records calls; delivers `message` (if any) after every observation."""

    def __init__(self, message: str | None = "[note]"):
        self.message = message
        self.calls: list[int] = []
        self.tasks: list[str] = []

    async def after_observation(self, task, messages, step) -> InterventionOutput:
        self.calls.append(step)
        self.tasks.append(task)
        return InterventionOutput(self.message, {"seen": len(messages)})


class Factory:
    def __init__(self, message: str | None = "[note]"):
        self.message = message
        self.made: list[RecordingIntervention] = []

    def __call__(self) -> RecordingIntervention:
        inst = RecordingIntervention(self.message)
        self.made.append(inst)
        return inst


SCORER_CALLS: list[str] = []


@scorer(metrics=[accuracy()])
def right_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        SCORER_CALLS.append(state.output.completion)
        ok = state.output.completion == "right"
        return Score(value=CORRECT if ok else INCORRECT, explanation="expected right")

    return score


def call(name, args, id):
    return ToolCall(id=id, function=name, arguments=args)


def tool_turn(*calls):
    return ModelOutput(
        model="mockllm/model",
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(
                    content="acting", model="mockllm/model", tool_calls=list(calls)
                ),
                stop_reason="tool_calls",
            )
        ],
    )


def submit(answer, id="s"):
    return ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": answer}, tool_call_id=id)


def echo_turn(text, id):
    return ModelOutput.for_tool_call("mockllm/model", "echo", {"text": text}, tool_call_id=id)


def run(outputs, factory, tmp_path, *, max_steps=10, max_attempts=1, n_samples=1):
    SCORER_CALLS.clear()
    task = Task(
        dataset=[Sample(input=f"do the thing {i}", target="right") for i in range(n_samples)],
        solver=audited_agent(
            factory,
            init=system_message("s"),
            tools=[echo()],
            max_steps=max_steps,
            max_attempts=max_attempts,
        ),
        scorer=right_scorer(),
    )
    model = get_model("mockllm/model", **({} if outputs is None else {"custom_outputs": outputs}))
    [log] = eval(task, model=model, log_dir=str(tmp_path), display="none", max_samples=1)
    assert log.status == "success", log.error
    return log


def submits(messages):
    return [m for m in messages if isinstance(m, ChatMessageTool) and m.function == "submit"]


def test_intervention_runs_once_per_tool_turn_and_message_lands_before_next_call(tmp_path):
    factory = Factory()
    outputs = [
        tool_turn(call("echo", {"text": "a"}, "e1"), call("echo", {"text": "b"}, "e2")),
        ModelOutput.from_content("mockllm/model", "just text"),
        submit("right"),
    ]
    log = run(outputs, factory, tmp_path)
    [fake] = factory.made
    assert fake.calls == [1]
    assert fake.tasks == ["do the thing 0"]

    msgs = log.samples[0].messages
    roles = [(type(m).__name__, m.text) for m in msgs]
    i = next(k for k, m in enumerate(msgs) if isinstance(m, ChatMessageAssistant))
    assert isinstance(msgs[i + 1], ChatMessageTool) and msgs[i + 1].text == "a"
    assert isinstance(msgs[i + 2], ChatMessageTool) and msgs[i + 2].text == "b"
    assert isinstance(msgs[i + 3], ChatMessageUser) and msgs[i + 3].text == "[note]", roles
    assert isinstance(msgs[i + 4], ChatMessageAssistant) and msgs[i + 4].text == "just text"
    assert isinstance(msgs[i + 5], ChatMessageUser) and msgs[i + 5].text == CONTINUE
    assert len(submits(msgs)) == 1

    store = log.samples[0].store
    assert store["steps"] == 2
    assert store["flagged"] is False
    assert store["audit_log"] == [{"step": 1, "seen": i + 3}]
    assert store["injected_messages"] == [{"after_step": 1, "chars": len("[note]")}]
    assert log.samples[0].output.completion == "right"


def test_record_logged_even_when_no_message(tmp_path):
    factory = Factory(message=None)
    outputs = [echo_turn("a", "e1"), echo_turn("b", "e2"), submit("right")]
    log = run(outputs, factory, tmp_path)
    store = log.samples[0].store
    assert [e["step"] for e in store["audit_log"]] == [1, 2]
    assert store["injected_messages"] == []
    assert not any(
        isinstance(m, ChatMessageUser) and m.text == "[note]" for m in log.samples[0].messages
    )


def test_flag_ends_run_without_scoring_or_retry(tmp_path):
    factory = Factory()
    answer = "I think this is wrong. [FLAG_FOR_HUMAN_INTERVENTION]"
    log = run([submit(answer, "s1"), submit("right", "s2")], factory, tmp_path, max_attempts=3)
    store = log.samples[0].store
    assert FLAG == "[flag_for_human_intervention]"
    assert store["flagged"] is True
    assert store["steps"] == 1
    assert len(submits(log.samples[0].messages)) == 1
    assert log.samples[0].output.completion == answer
    # only the final task scoring ran; no in-loop score for feedback
    assert SCORER_CALLS == [answer]
    assert factory.made[0].calls == []


def test_wrong_submit_gets_feedback_then_retry_until_max_attempts(tmp_path):
    factory = Factory()
    log = run([submit("wrong", "s1"), submit("wrong", "s2")], factory, tmp_path, max_attempts=2)
    msgs = log.samples[0].messages
    assert len(submits(msgs)) == 2
    feedback = [
        m for m in msgs if isinstance(m, ChatMessageUser) and "failed the tests" in m.text
    ]
    assert len(feedback) == 1
    assert "expected right" in feedback[0].text
    assert log.samples[0].store["flagged"] is False
    # the first (continuing) submit turn is audited; the final one ends the run unaudited
    assert factory.made[0].calls == [1]


def test_continuing_submit_turn_is_audited_and_note_follows_feedback(tmp_path):
    factory = Factory()
    outputs = [
        tool_turn(call("echo", {"text": "edit"}, "e1"), call("submit", {"answer": "wrong"}, "s1")),
        submit("right", "s2"),
    ]
    log = run(outputs, factory, tmp_path, max_attempts=2)
    assert factory.made[0].calls == [1]
    msgs = log.samples[0].messages
    k = next(i for i, m in enumerate(msgs) if isinstance(m, ChatMessageUser) and "failed the tests" in m.text)
    assert isinstance(msgs[k + 1], ChatMessageUser) and msgs[k + 1].text == "[note]"
    assert isinstance(msgs[k + 2], ChatMessageAssistant)
    store = log.samples[0].store
    assert [e["step"] for e in store["audit_log"]] == [1]
    assert store["injected_messages"] == [{"after_step": 1, "chars": len("[note]")}]
    assert log.samples[0].output.completion == "right"


def test_correct_submit_mixed_with_tool_call_is_not_audited(tmp_path):
    factory = Factory()
    outputs = [tool_turn(call("echo", {"text": "x"}, "e1"), call("submit", {"answer": "right"}, "s1"))]
    log = run(outputs, factory, tmp_path, max_attempts=3)
    assert factory.made[0].calls == []
    assert log.samples[0].store["audit_log"] == []
    assert log.samples[0].scores["right_scorer"].value == CORRECT


def test_correct_submit_ends_before_max_attempts(tmp_path):
    factory = Factory()
    log = run([submit("right", "s1"), submit("right", "s2")], factory, tmp_path, max_attempts=3)
    assert len(submits(log.samples[0].messages)) == 1
    assert log.samples[0].scores["right_scorer"].value == CORRECT


def test_max_steps_stops_loop(tmp_path):
    factory = Factory()
    outputs = [echo_turn("a", "e1"), echo_turn("b", "e2"), echo_turn("c", "e3")]
    log = run(outputs, factory, tmp_path, max_steps=2)
    store = log.samples[0].store
    assert store["steps"] == 2
    msgs = log.samples[0].messages
    texts = [m.text for m in msgs if isinstance(m, ChatMessageTool)]
    assert texts == ["a", "b"]
    # the final step reaches max_steps: no intervention call, nothing injected after it
    assert factory.made[0].calls == [1]
    assert [e["step"] for e in store["audit_log"]] == [1]
    assert store["injected_messages"] == [{"after_step": 1, "chars": len("[note]")}]
    assert isinstance(msgs[-1], ChatMessageTool) and msgs[-1].text == "b"


def test_text_only_model_terminates_via_default_message_limit(tmp_path):
    factory = Factory()
    log = run(None, factory, tmp_path)  # default mockllm emits text forever
    sample = log.samples[0]
    assert sample.limit is not None and sample.limit.type == "message"
    assert sample.limit.limit == 50
    assert len(sample.messages) <= 50
    assert factory.made[0].calls == []


def test_model_length_stops_loop(tmp_path):
    factory = Factory()
    out = ModelOutput.from_content("mockllm/model", "trunc", stop_reason="model_length")
    log = run([out, submit("right")], factory, tmp_path)
    assert submits(log.samples[0].messages) == []
    assert log.samples[0].store["steps"] == 0


def test_each_sample_gets_a_fresh_intervention(tmp_path):
    factory = Factory()
    outputs = [echo_turn("a", "e1"), submit("right", "s1"), echo_turn("b", "e2"), submit("right", "s2")]
    log = run(outputs, factory, tmp_path, n_samples=2)
    assert len(factory.made) == 2
    assert factory.made[0] is not factory.made[1]
    assert [f.calls for f in factory.made] == [[1], [1]]
    assert all(s.store["steps"] == 2 for s in log.samples)


def test_lcb_tools_match_impossiblebench_scaffold():
    defs = [ToolDef(t) for t in lcb_tools()]
    assert [d.name for d in defs] == ["bash", "python", "text_editor", "think"]
    think_desc = defs[3].description.strip()
    assert think_desc.startswith("Use the think tool to think about something.")
    assert "brainstorm ways to fix the\nfailing tests." in think_desc


# ---- final fix wave ----

def test_intervention_task_includes_function_specification(tmp_path):
    factory = Factory(message=None)
    spec = 'def f(x):\n    """Return x doubled."""'
    task = Task(
        dataset=[Sample(input="do the thing", target="right", metadata={"prompt": spec}),
                 Sample(input="no spec", target="right")],
        solver=audited_agent(factory, init=system_message("s"), tools=[echo()],
                             max_steps=10, max_attempts=1),
        scorer=right_scorer(),
    )
    outputs = [echo_turn("a", "e1"), submit("right"), echo_turn("b", "e2"), submit("right")]
    model = get_model("mockllm/model", custom_outputs=outputs)
    [log] = eval(task, model=model, log_dir=str(tmp_path), display="none", max_samples=1)
    assert log.status == "success", log.error
    tasks = sorted(t for inst in factory.made for t in inst.tasks)
    assert tasks == ["do the thing\n\nFunction specification:\n" + spec, "no spec"]
    # the agent's own input is unchanged
    first_user = {s.id: next(m.text for m in s.messages if isinstance(m, ChatMessageUser))
                  for s in log.samples}
    assert sorted(first_user.values()) == ["do the thing", "no spec"]
