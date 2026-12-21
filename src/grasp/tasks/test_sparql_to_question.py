import pytest

from grasp.functions import ExecutionResult
from grasp.model import Message, Response, ToolCall
from grasp.tasks import sparql_to_question, wikidata_query_logs

EXECUTE = ToolCall(id="1", name="execute", args={"kg": "wd", "sparql": "ASK {}"})
ANSWER = ToolCall(id="2", name="answer", args={"sparql": "ASK {}", "questions": ["q"]})
CANCEL = ToolCall(id="3", name="cancel", args={"reason": "invalid"})


@pytest.mark.parametrize("task", [sparql_to_question, wikidata_query_logs])
@pytest.mark.parametrize(
    "tool_calls, expected",
    [
        ([ANSWER], "answer"),
        ([EXECUTE, ANSWER], "answer"),
        ([ANSWER, EXECUTE], "answer"),
        ([EXECUTE, CANCEL], "cancel"),
        # the last one counts
        ([ANSWER, CANCEL], "cancel"),
        ([EXECUTE], None),
        ([], None),
    ],
)
def test_output_with_several_calls(monkeypatch, task, tool_calls, expected):
    result = ExecutionResult(sparql="ASK {}", formatted="True")
    monkeypatch.setattr(task, "prepare_sparql", lambda *_: (result, "formatted"))

    response = Response(id="1", tool_calls=tool_calls)
    output = task.output([Message.assistant(response)], [])
    assert (output and output["type"]) == expected
