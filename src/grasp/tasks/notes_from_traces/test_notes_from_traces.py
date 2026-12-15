from grasp.model import Message, Response
from grasp.tasks.feedback import Feedback, format_feedback
from grasp.tasks.notes_from_traces import format_output


def test_format_output():
    feedback = format_feedback(Feedback(status="done", feedback="ok"))
    messages = [
        Message.system("system"),
        Message.user("question"),
        Message(role="assistant", content=Response(id="1", message="answer")),
        Message.user(feedback, name="feedback"),
    ]
    # traces are formatted after dumping and loading, which drops the names
    loaded = [Message(**message.model_dump()) for message in messages]
    formatted = format_output({"formatted": "output"}, loaded, level=2)
    assert formatted == "\n\n".join(
        [
            "## Step 1\n\nanswer",
            f"## Feedback\n\n{feedback}",
            "## Output after 1 steps\n\noutput",
        ]
    )
