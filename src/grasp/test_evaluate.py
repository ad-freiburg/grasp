from unittest.mock import Mock

import pytest
from universal_ml_utils.io import dump_json, dump_jsonl, load_json

from grasp.configs import JudgeConfig, KgInfo
from grasp.evaluate import evaluate_f1, evaluate_with_judge, get_evaluation_file

SPARQL = "ASK { ?s ?p ?o }"


@pytest.fixture
def evaluate(monkeypatch, tmp_path):
    # evaluate a single correct prediction and return the last request
    def run(params: dict[str, str], endpoint: str | None = None) -> tuple:
        info = KgInfo(
            endpoint="http://kg",
            headers={"X-Api-Key": "key"},
            params=params,
        )
        # a new response for each request, as it can only be read once
        post = Mock(
            side_effect=lambda *_, **__: Mock(
                iter_content=lambda **_: iter([b'{"boolean": true}']),
            )
        )
        monkeypatch.setattr("grasp.evaluate.load_kg_info", lambda kg: info)
        monkeypatch.setattr("grasp.sparql.execute.requests.post", post)
        monkeypatch.setattr(
            "grasp.sparql.execute.qlever_timeout_limit",
            lambda *_: 30.0,
        )

        inputs = str(tmp_path / "inputs.jsonl")
        dump_jsonl([{"id": "1", "question": "?", "sparql": SPARQL}], inputs)
        predictions = str(tmp_path / "predictions.jsonl")
        prediction = {
            "id": "1",
            "type": "output",
            "output": {"sparql": SPARQL},
            "elapsed": 1.0,
        }
        dump_jsonl([prediction], predictions)

        evaluate_f1("test", inputs, predictions, endpoint, timeout=300.0)
        evaluations = load_json(get_evaluation_file(predictions))
        assert evaluations["1"]["prediction"]["score"] == 1.0

        target, pred = post.call_args_list
        assert target == pred
        return pred.args[0], pred.kwargs["headers"], pred.kwargs["data"]

    return run


def test_evaluation_timeout_with_token(evaluate):
    endpoint, headers, data = evaluate({"access-token": "token", "timeout": "120s"})
    assert endpoint == "http://kg"
    assert headers["X-Api-Key"] == "key"
    assert data == {"access-token": "token", "timeout": "300000ms", "query": SPARQL}


def test_limited_timeout_without_token(evaluate):
    _, _, data = evaluate({"send": "100"})
    assert data == {"send": "100", "timeout": "30000ms", "query": SPARQL}


def test_no_headers_and_params_for_other_endpoint(evaluate):
    endpoint, headers, data = evaluate({"access-token": "token"}, "http://other")
    assert endpoint == "http://other"
    assert "X-Api-Key" not in headers
    assert data == {"timeout": "30000ms", "query": SPARQL}


def test_judge_prediction_files_must_match(monkeypatch, tmp_path):
    monkeypatch.setattr("grasp.evaluate.get_model", Mock())
    inputs, a, b = [str(tmp_path / f"{name}.jsonl") for name in ["inputs", "a", "b"]]
    for path in [inputs, a, b]:
        dump_jsonl([], path)
    evaluation = str(tmp_path / "evaluation.json")
    dump_json({"prediction_files": [a, b], "evaluations": {}}, evaluation)
    config = JudgeConfig(model="judge")

    evaluate_with_judge(inputs, [a, b], evaluation, config)
    with pytest.raises(ValueError, match="different order"):
        evaluate_with_judge(inputs, [b, a], evaluation, config)

    evaluate_with_judge(inputs, [b, a], evaluation, config, overwrite=True)
    assert load_json(evaluation)["prediction_files"] == [b, a]
