import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from universal_ml_utils.io import dump_json, dump_jsonl, load_json

import grasp.apps.expert as expert


@pytest.fixture
def files(tmp_path: Path) -> dict[str, str]:
    paths = {name: str(tmp_path / f"{name}.jsonl") for name in ["inputs", "a", "b"]}
    paths["evaluation"] = str(tmp_path / "evaluation.json")
    dump_jsonl([{"id": "1", "question": "Old?"}], paths["inputs"])
    # null values in the old message format
    messages = [
        {"role": "assistant", "content": None, "tool_calls": None},
        {"role": "assistant", "content": "Done", "reasoning_content": None},
    ]
    for name in ["a", "b"]:
        dump_jsonl([{"id": "1", "output": None, "messages": messages}], paths[name])
    return paths


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, files: dict[str, str]):
    def start(*predictions: str) -> AppTest:
        args = [files["inputs"], *[files[name] for name in predictions]]
        monkeypatch.setattr(
            sys,
            "argv",
            ["expert.py", *args, "--evaluation", files["evaluation"]],
        )
        test = AppTest.from_file(expert.__file__, default_timeout=30).run()
        assert not test.exception
        return test

    return start


def save(app: AppTest) -> None:
    [button] = [button for button in app.button if button.label == "Save"]
    button.click().run()
    assert not app.exception


def test_null_message_content(app):
    test = app("a", "b")
    assert [m.value for m in test.markdown].count("Done") == 2


def test_changed_files_are_reloaded(app, files: dict[str, str]):
    test = app("a", "b")
    assert "Old?" in [m.value for m in test.markdown]
    dump_jsonl([{"id": "1", "question": "New question?"}], files["inputs"])
    test.run()
    assert "New question?" in [m.value for m in test.markdown]


def test_save_needs_choice(monkeypatch, app, files: dict[str, str]):
    with monkeypatch.context() as m:
        # deselected, which AppTest does not support
        m.setattr("streamlit.segmented_control", lambda *_, **__: None)
        test = app("a", "b")
        save(test)
        assert "select the best candidate" in test.error[0].value
        assert not Path(files["evaluation"]).exists()

    save(app("a", "b"))
    assert load_json(files["evaluation"])["evaluations"]["1"]["verdict"] is None


def test_prediction_files_must_match(app, files: dict[str, str]):
    evaluation = {
        "prediction_files": [files["a"], files["b"]],
        "expert_config": {"kg_config": None, "evaluator": "expert"},
        "evaluations": {},
    }
    dump_json(evaluation, files["evaluation"])
    assert not app("a", "b").error

    test = app("b", "a")
    assert "different order" in test.error[0].value
    assert not test.button
