import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import (
    BaseModel,
    Field,
    SerializeAsAny,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from grasp.configs import ModelConfig
from grasp.function_args import add_enums, strict_json_schema


class ToolCallResult(BaseModel):
    # type tells apps how to display the result, formatted is what the
    # model sees; subclasses add structured fields
    type: str = "text"
    formatted: str


def format_duration(seconds: int) -> str:
    minutes, seconds = divmod(seconds, 60)
    if minutes == 0:
        return f"{seconds}s"
    elif seconds == 0:
        return f"{minutes:,}m"
    return f"{minutes:,}m {seconds}s"


class LimitUsage(BaseModel):
    # steps and seconds used after a function call, out of the limits
    steps: int
    max_steps: int
    elapsed: float
    max_time: float | None = None

    def format(self) -> str:
        steps = min(self.steps, self.max_steps)
        parts = [
            f"{steps:,} of {self.max_steps:,} steps ({self.max_steps - steps:,} left)"
        ]
        if self.max_time is not None:
            used = min(self.elapsed, self.max_time)
            parts.append(
                f"{format_duration(math.floor(used))} of "
                f"{format_duration(math.ceil(self.max_time))} "
                f"({format_duration(math.ceil(self.max_time - used))} left)"
            )
        return f"Used {', '.join(parts)}."


@dataclass
class FunctionDefinition:
    # a function offered to the model; enums limit arguments to values known
    # at runtime, e.g. kg, also nested ones
    name: str
    description: str
    args: type[BaseModel] | None = None
    enums: dict[str, Sequence[str | None]] | None = None

    def schema(self) -> dict[str, Any]:
        # strict definition for the model APIs
        if self.args is None:
            # an empty object schema makes some vllm models generate endlessly
            return {
                "name": self.name,
                "description": self.description,
                "parameters": {},
            }
        parameters = strict_json_schema(self.args)
        add_enums(parameters, self.enums or {})
        return {
            "name": self.name,
            "description": self.description,
            "parameters": parameters,
            "strict": True,
        }


class ToolCall(BaseModel):
    id: str
    name: str
    args: dict[str, Any]
    # serialize as any to keep the fields of subclasses
    result: SerializeAsAny[ToolCallResult] | None = None
    error: str | None = None
    # wall-clock time in seconds spent executing this function call
    elapsed: float | None = None
    # step and time limits after this call, if shown to the model
    limits: LimitUsage | None = None

    @field_validator("result", mode="before")
    @classmethod
    def result_from_str(cls, result: Any) -> Any:
        # the app sends messages with plain string results from old
        # conversations back for follow-ups
        if isinstance(result, str):
            return ToolCallResult(formatted=result)
        return result


class Reasoning(BaseModel):
    id: str
    content: str | None = None
    summary: str | None = None
    encrypted_content: str | None = None


class ResponseMessage(BaseModel):
    id: str
    content: str


def strip_none(s: str | None) -> str | None:
    if s is None:
        return None

    s = s.strip()
    if not s:
        return None

    return s


def check_api_response(response: Any, expected: type, endpoint: str | None) -> None:
    # both the openai and the anthropic sdk hand back the raw response body as
    # a plain string if the endpoint answers with a 2xx status but something
    # that is not the expected object, for example an html error page from a
    # proxy in front of a model server that is down; without this check that
    # only surfaces as a confusing AttributeError while converting the response
    if isinstance(response, expected):
        return

    body = str(response)
    if len(body) > 500:
        body = body[:500] + "..."

    # qualify with the sdk package, since both sdks have generic type names
    # like Response and Message that also exist in grasp itself
    name = f"{expected.__module__.split('.')[0]}.{expected.__name__}"
    raise ValueError(
        f"Expected {name} from {endpoint or 'the default model endpoint'}, "
        f"but got {type(response).__name__}: {body}"
    )


class Response(BaseModel):
    id: str
    message: str | ResponseMessage | None = None
    reasoning: Reasoning | None = None
    tool_calls: list[ToolCall] = []
    usage: dict | None = None
    prompt_token_ids: list[int] | None = None
    token_ids: list[int] | None = None
    token_logprobs: list[float] | None = None
    token_texts: list[str] | None = None
    # wall-clock time in seconds spent generating this response
    elapsed: float | None = None
    raw: Any = Field(default=None, exclude=True)

    @property
    def is_empty(self) -> bool:
        return self.message is None and self.reasoning is None and not self.tool_calls

    @property
    def message_content(self) -> str | None:
        if isinstance(self.message, str):
            return self.message
        elif isinstance(self.message, ResponseMessage):
            return self.message.content
        return None

    @property
    def has_content(self) -> bool:
        # a message object with an empty string is not content
        content = self.message_content
        return bool(content and content.strip()) or self.has_reasoning_content

    @property
    def has_reasoning_content(self) -> bool:
        return self.reasoning_content is not None

    @property
    def reasoning_content(self) -> str | None:
        if self.reasoning is None:
            return None
        return self.reasoning.content or self.reasoning.summary

    def get_content(self) -> dict[str, str]:
        content = {}

        if self.has_reasoning_content:
            reasoning: str = self.reasoning.content or self.reasoning.summary  # type: ignore
            content["reasoning"] = reasoning

        if isinstance(self.message, str):
            content["content"] = self.message
        elif isinstance(self.message, ResponseMessage):
            content["content"] = self.message.content

        return content

    def hash(self) -> str:
        msg: dict[str, Any] = {
            "msg": self.message.content
            if isinstance(self.message, ResponseMessage)
            else self.message,
            "reasoning": self.reasoning.model_dump(exclude={"id"})
            if self.reasoning
            else None,
            "tool_calls": sorted(
                (tc.name, json.dumps(tc.args, sort_keys=True)) for tc in self.tool_calls
            ),
        }
        return json.dumps(msg, sort_keys=True)


class Message(BaseModel):
    # marks messages added by grasp itself, e.g. feedback, never sent to the model
    name: str | None = None
    role: str
    content: str | Response
    # messages behind a feedback message, never sent to the model
    trace: list["Message"] | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if self.name is None:
            data.pop("name", None)
        if self.trace is None:
            data.pop("trace", None)
        return data

    @staticmethod
    def system(content: str, name: str | None = None) -> "Message":
        return Message(name=name, role="system", content=content)

    @staticmethod
    def user(content: str, name: str | None = None) -> "Message":
        return Message(name=name, role="user", content=content)

    @staticmethod
    def assistant(content: Response, name: str | None = None) -> "Message":
        return Message(name=name, role="assistant", content=content)


class Model:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def __call__(
        self,
        messages: list[Message],
        fns: list[FunctionDefinition],
        config: ModelConfig | None = None,
    ) -> Response:
        start = time.monotonic()
        # the model APIs get the definitions as schemas
        response = self.call(messages, [fn.schema() for fn in fns], config)
        response.elapsed = time.monotonic() - start
        return response

    def call(
        self,
        messages: list[Message],
        fns: list[dict],
        config: ModelConfig | None = None,
    ) -> Response:
        raise NotImplementedError
