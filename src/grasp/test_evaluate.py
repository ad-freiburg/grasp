import pytest
from universal_ml_utils.io import dump_jsonl, load_json

from grasp.configs import KgInfo
from grasp.evaluate import evaluate_f1, get_evaluation_file
from grasp.sparql.types import AskResult


@pytest.fixture
def evaluate(monkeypatch, tmp_path):
    # evaluate a single correct prediction and return the executed requests
    info = KgInfo(
        endpoint="http://kg",
        headers={"X-Api-Key": "key"},
        params={"access-token": "token"},
    )
    requests: list[tuple] = []

    def execute(sparql, endpoint, parser, headers, params, **kwargs):
        requests.append((endpoint, headers, params))
        return AskResult(True)

    monkeypatch.setattr("grasp.evaluate.load_kg_info", lambda kg: info)
    monkeypatch.setattr("grasp.evaluate.execute", execute)

    def run(endpoint: str | None = None) -> list[tuple]:
        sparql = "ASK { ?s ?p ?o }"
        inputs = tmp_path / "inputs.jsonl"
        dump_jsonl([{"id": "1", "question": "?", "sparql": sparql}], str(inputs))
        predictions = str(tmp_path / "predictions.jsonl")
        prediction = {
            "id": "1",
            "type": "output",
            "output": {"sparql": sparql},
            "elapsed": 1.0,
        }
        dump_jsonl([prediction], predictions)

        evaluate_f1("test", str(inputs), predictions, endpoint)
        evaluations = load_json(get_evaluation_file(predictions))
        assert evaluations["1"]["prediction"]["score"] == 1.0
        return requests

    return run


def test_headers_and_params_from_info(evaluate):
    request = ("http://kg", {"X-Api-Key": "key"}, {"access-token": "token"})
    assert evaluate() == [request, request]


def test_no_headers_and_params_for_other_endpoint(evaluate):
    request = ("http://other", None, None)
    assert evaluate("http://other") == [request, request]
