import io
import json
import sys

import pytest

import grasp.cli as cli


def set_args(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(cli, "get_available_knowledge_graphs", lambda: ["ex"])
    monkeypatch.setattr(sys, "argv", ["grasp", *args])


@pytest.mark.parametrize(
    "command",
    [
        ["f1", "ex", "in.jsonl", "pred.jsonl"],
        ["judge", "judge.yaml", "in.jsonl", "pred.jsonl", "eval.json"],
    ],
)
def test_evaluate_flags_after_subcommand(
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
):
    set_args(monkeypatch, "evaluate", *command)
    args = cli.parse_args()
    assert not args.overwrite and not args.retry_failed

    set_args(monkeypatch, "evaluate", *command, "--overwrite", "--retry-failed")
    args = cli.parse_args()
    assert args.overwrite and args.retry_failed


def test_evaluate_expert_exit_code(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cli, "evaluate_with_expert", lambda *args: 3)
    set_args(monkeypatch, "evaluate", "expert", "in.jsonl", "pred.jsonl", "eval.json")
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 3


def test_profile_windows_must_be_positive(monkeypatch: pytest.MonkeyPatch):
    set_args(monkeypatch, "index", "ex", "shapes", "--profile-windows", "1")
    assert cli.parse_args().profile_windows == 1

    set_args(monkeypatch, "index", "ex", "shapes", "--profile-windows", "0")
    with pytest.raises(SystemExit):
        cli.parse_args()


def test_examples_device(monkeypatch: pytest.MonkeyPatch):
    models = []

    class Index:
        @staticmethod
        def build(*args) -> None:
            pass

    monkeypatch.setattr(
        cli,
        "SentenceTransformerModel",
        lambda *args: models.append(args),
    )
    monkeypatch.setattr(cli, "task_to_index", lambda task: Index)
    set_args(
        monkeypatch,
        *["examples", "in.jsonl", "out", "Examples"],
        *["--emb-model", "model", "--emb-device", "cpu"],
    )
    cli.main()
    assert models == [("model", "cpu")]


@pytest.mark.parametrize(
    "flags, expected",
    [
        ([], ["a", "b", "c"]),
        (["--take", "0"], []),
        (["--take", "2"], ["a", "b"]),
        (["--skip", "1", "--take", "1"], ["b"]),
    ],
)
def test_file_take(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    expected: list[str],
):
    def generate(task, ipt, *args, **kwargs):
        yield from ()
        return {"input": ipt}

    monkeypatch.setattr(cli, "load_config", lambda path: {})
    monkeypatch.setattr(cli, "setup", lambda config: ([], {}))
    monkeypatch.setattr(cli, "load_example_indices", lambda *args: {})
    monkeypatch.setattr(cli, "load_notes", lambda config: ([], {}))
    monkeypatch.setattr(cli, "generate", generate)
    # blank lines are skipped
    lines = [json.dumps({"question": q}) for q in "abc"]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n\n".join(lines) + "\n\n"))
    set_args(monkeypatch, "file", "run.yaml", *flags)
    cli.main()
    outputs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [output["input"] for output in outputs] == expected
