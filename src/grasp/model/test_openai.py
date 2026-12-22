from openai.types.responses import Response as OpenAIResponse
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseUsage,
)

from grasp.configs import ModelConfig
from grasp.model.openai import OpenAIResponsesModel


def message(*content: dict) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="msg",
        type="message",
        role="assistant",
        status="completed",
        content=list(content),  # type: ignore
    )


def text(text: str) -> dict:
    return {"type": "output_text", "text": text, "annotations": []}


def call(arguments: str) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(
        type="function_call",
        call_id="call",
        name="answer",
        arguments=arguments,
    )


def respond(monkeypatch, *output):
    model = OpenAIResponsesModel(ModelConfig(model_api_key="key"))
    response = OpenAIResponse.model_construct(
        id="resp",
        output=list(output),
        usage=ResponseUsage.model_construct(),
    )
    monkeypatch.setattr(
        model.client.responses,
        "create",
        lambda **_: response,
    )
    return model.call([], [])


def test_message(monkeypatch):
    response = respond(monkeypatch, message(text("a"), text("b")), call('{"x": 1}'))
    assert response.message_content == "a\n\nb"
    assert response.tool_calls[0].args == {"x": 1}


def test_message_without_content(monkeypatch):
    response = respond(monkeypatch, message(), call('{"x": 1}'))
    assert response.message is None
    assert len(response.tool_calls) == 1


def test_refusal(monkeypatch):
    refusal = {"type": "refusal", "refusal": "I cannot help with that."}
    response = respond(monkeypatch, message(refusal))
    assert response.message_content == "I cannot help with that."
