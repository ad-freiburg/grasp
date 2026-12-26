import uuid

from grasp.configs import GraspConfig
from grasp.core import generate
from grasp.model import Model, Response, ToolCall


class FakeModel(Model):
    # calls a function until the limit is reached, then answers
    def __init__(self, config: GraspConfig):
        super().__init__(config)
        self.offered: list[list[str]] = []

    def call(self, messages, fns, config=None) -> Response:
        self.offered.append([fn["name"] for fn in fns])
        if messages[-1].name == "limit":
            return Response(id=uuid.uuid4().hex, message="Hamburg")

        # distinct arguments, otherwise the loop detection kicks in
        tool_call = ToolCall(
            id=uuid.uuid4().hex,
            name="list",
            args={"step": len(self.offered)},
        )
        return Response(id=uuid.uuid4().hex, tool_calls=[tool_call])


def run(**config_kwargs) -> tuple[FakeModel, list[dict]]:
    config = GraspConfig(**config_kwargs)
    model = FakeModel(config)
    events = list(
        generate(
            "general-qa",
            "Where was Angela Merkel born?",
            config,
            [],
            custom_model=model,
            yield_output=True,
        )
    )
    return model, events


def test_last_step_keeps_functions():
    model, events = run(max_steps=2)
    assert len(model.offered) == 3
    assert model.offered[0]
    assert model.offered[-1] == model.offered[0]
    output = events[-1]
    assert output["output"]["output"] == "Hamburg"
    assert output["error"] is None


def test_no_sparql_qa_feedback():
    model, events = run(max_steps=2, feedback=True)
    # no further calls for feedback
    assert len(model.offered) == 3
    assert not [event for event in events if event["type"] == "feedback"]
    assert events[-1]["error"] is None
