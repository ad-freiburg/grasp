import json
from unittest.mock import Mock

import pytest
import requests

from grasp.configs import GraspConfig, KgInfo
from grasp.manager import KgManager
from grasp.sparql.execute import (
    SparqlExecuteException,
    execute,
    parse_qlever_duration,
    stream_result,
)
from grasp.sparql.types import (
    AskResult,
    Binding,
    GraphResult,
    ResultFormat,
    SelectResult,
)
from grasp.sparql.utils import load_ntriples_parser, load_sparql_parser

NT_PARSER = load_ntriples_parser()


class _FakeResponse:
    def __init__(self, data: dict, chunk_size: int = 16) -> None:
        self.data = json.dumps(data).encode("utf-8")
        self.encoding = "utf-8"
        self.chunk_size = chunk_size
        self.closed = False

    def iter_content(self, chunk_size: int | None = None):
        chunk_size = self.chunk_size if chunk_size is None else chunk_size
        for i in range(0, len(self.data), chunk_size):
            yield self.data[i : i + chunk_size]

    def raise_for_status(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class TestStreamResultJson:
    def test_streams_select_result(self):
        data = {
            "head": {"vars": ["x"]},
            "results": {
                "bindings": [
                    {"x": {"type": "uri", "value": "http://example.org/entity/e1"}},
                    {"x": {"type": "uri", "value": "http://example.org/entity/e2"}},
                ]
            },
        }
        response = _FakeResponse(data)

        result = stream_result("SELECT ?x WHERE { ?x ?p ?o }", response)  # type: ignore

        assert result == SelectResult(["x"], data["results"]["bindings"])
        assert response.closed

    def test_errors_when_select_result_exceeds_max_rows(self):
        data = {
            "head": {"vars": ["x"]},
            "results": {
                "bindings": [
                    {"x": {"type": "uri", "value": "http://example.org/entity/e1"}},
                    {"x": {"type": "uri", "value": "http://example.org/entity/e2"}},
                ]
            },
        }
        response = _FakeResponse(data)

        with pytest.raises(SparqlExecuteException, match="exceeded 1 rows"):
            stream_result(
                "SELECT ?x WHERE { ?x ?p ?o }",
                response,  # type: ignore
                sparql_result_max_rows=1,
            )
        assert response.closed

    def test_truncates_select_result_at_max_rows(self):
        data = {
            "head": {"vars": ["x"]},
            "results": {
                "bindings": [
                    {"x": {"type": "uri", "value": "http://example.org/entity/e1"}},
                    {"x": {"type": "uri", "value": "http://example.org/entity/e2"}},
                ]
            },
        }
        response = _FakeResponse(data)

        result = stream_result(
            "SELECT ?x WHERE { ?x ?p ?o }",
            response,  # type: ignore
            sparql_result_max_rows=1,
            truncate=True,
        )
        assert isinstance(result, SelectResult)
        assert len(result) == 1
        assert not result.complete
        assert response.closed

    def test_streams_ask_result(self):
        data = {"head": {}, "boolean": True}
        response = _FakeResponse(data)

        result = stream_result("ASK { ?x ?p ?o }", response)  # type: ignore

        assert result == AskResult(True)
        assert response.closed


class _FakeTriplesResponse:
    def __init__(self, text: str) -> None:
        self.lines = text.encode("utf-8").split(b"\n")
        self.closed = False

    def iter_lines(self, delimiter: bytes | None = None):
        yield from self.lines

    def raise_for_status(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class TestStreamResultNtriples:
    def test_parses_terms_and_skips_duplicates(self):
        response = _FakeTriplesResponse(
            "<http://ex/s> <http://ex/p> <http://ex/o> .\n"
            "<http://ex/s> <http://ex/p> <http://ex/o> .\n"
            '<http://ex/s> <http://ex/label> "a \\"b\\"\\nc \\u00e9 日本 \\U0001F600"@en .\n'
            '_:b0 <http://ex/n> "5"^^<http://www.w3.org/2001/XMLSchema#int> .\n'
        )

        result = stream_result(
            "CONSTRUCT WHERE { ?s ?p ?o }",
            response,  # type: ignore
            ResultFormat.NTRIPLES,
            NT_PARSER,
        )

        assert isinstance(result, GraphResult)
        assert result.complete
        triples = result.triples
        assert len(triples) == 3
        assert triples[0] == (
            Binding("uri", "http://ex/s"),
            Binding("uri", "http://ex/p"),
            Binding("uri", "http://ex/o"),
        )
        assert triples[1][2] == Binding("literal", 'a "b"\nc é 日本 😀', lang="en")
        assert triples[2][0] == Binding("bnode", "b0")
        assert triples[2][2] == Binding(
            "literal",
            "5",
            datatype="http://www.w3.org/2001/XMLSchema#int",
        )
        assert response.closed

    def test_truncates_at_max_rows(self):
        response = _FakeTriplesResponse(
            "<http://ex/s> <http://ex/p> <http://ex/o1> .\n"
            "<http://ex/s> <http://ex/p> <http://ex/o1> .\n"
            "<http://ex/s> <http://ex/p> <http://ex/o2> .\n"
            "<http://ex/s> <http://ex/p> <http://ex/o3> .\n"
        )

        result = stream_result(
            "CONSTRUCT WHERE { ?s ?p ?o }",
            response,  # type: ignore
            ResultFormat.NTRIPLES,
            NT_PARSER,
            sparql_result_max_rows=2,
            truncate=True,
        )

        assert isinstance(result, GraphResult)
        assert [obj.value for _, _, obj in result.triples] == [
            "http://ex/o1",
            "http://ex/o2",
        ]
        assert not result.complete
        assert response.closed

    def test_invalid_line(self):
        response = _FakeTriplesResponse("<http://ex/s> <http://ex/p> true .\n")

        with pytest.raises(SparqlExecuteException, match="Invalid N-Triples"):
            stream_result(
                "CONSTRUCT WHERE { ?s ?p ?o }",
                response,  # type: ignore
                ResultFormat.NTRIPLES,
                NT_PARSER,
            )

        assert response.closed


def settings_response(limit: str = "30s", status_code: int = 200) -> Mock:
    response = Mock(status_code=status_code)
    response.json.return_value = {"default-query-timeout": limit}
    return response


@pytest.fixture
def get(monkeypatch):
    # answer requests for the settings of a QLever endpoint
    monkeypatch.setattr("grasp.sparql.execute.QLEVER_TIMEOUT_LIMITS", {})
    get = Mock(return_value=settings_response())
    monkeypatch.setattr("grasp.sparql.execute.requests.get", get)
    return get


@pytest.mark.usefixtures("get")
class TestServerTimeout:
    @pytest.fixture
    def posted(self, monkeypatch):
        # capture the POST data and answer with an ASK result
        posted: list[dict] = []

        def post(endpoint, data, **kwargs):
            posted.append(data)
            return _FakeResponse({"boolean": True})

        monkeypatch.setattr("grasp.sparql.execute.requests.post", post)
        return posted

    def manager(self, **kwargs) -> KgManager:
        info = KgInfo(endpoint="http://test", **kwargs)
        return KgManager("test", **info.model_dump())

    def test_limited_without_token(self, posted, get):
        manager = self.manager()
        for timeout in [5.5, 300.0]:
            manager.execute_sparql("ASK { ?s ?p ?o }", timeout)
        assert [data["timeout"] for data in posted] == ["5500ms", "30000ms"]
        # settings are only requested once
        assert get.call_count == 1

    def test_not_limited_with_token(self, posted, get):
        manager = self.manager(params={"access-token": "token"})
        manager.execute_sparql("ASK { ?s ?p ?o }", 300.0)
        manager = self.manager(headers={"Authorization": "Bearer token"})
        manager.execute_sparql("ASK { ?s ?p ?o }", 300.0)
        assert [data["timeout"] for data in posted] == ["300000ms", "300000ms"]
        assert get.call_count == 0

    @pytest.mark.parametrize(
        "failure",
        [
            requests.ConnectionError(),
            settings_response(status_code=401),
            settings_response(status_code=503),
        ],
    )
    def test_limit_requested_again_after_failure(self, posted, get, failure):
        get.side_effect = [failure, settings_response()]
        manager = self.manager()
        for _ in range(2):
            manager.execute_sparql("ASK { ?s ?p ?o }", 300.0)
        assert [data["timeout"] for data in posted] == ["300000ms", "30000ms"]

    def test_endpoint_without_limit(self, posted, get):
        get.return_value.json.return_value = {}
        manager = self.manager()
        for _ in range(2):
            manager.execute_sparql("ASK { ?s ?p ?o }", 300.0)
        assert [data["timeout"] for data in posted] == ["300000ms", "300000ms"]
        assert get.call_count == 1

    def test_execute_and_info_timeouts(self, posted):
        manager = self.manager()
        manager.execute_sparql(
            "ASK { ?s ?p ?o }",
            GraspConfig().sparql_request_timeout,
        )
        # same timeouts as for info queries
        manager.execute_sparql("ASK { ?s ?p ?o }", (4.0, 6.0))
        assert [data["timeout"] for data in posted] == ["30000ms", "6000ms"]

    def test_disabled(self, posted):
        manager = self.manager(backend="other")
        manager.execute_sparql("ASK { ?s ?p ?o }", (6.0, 30.0))
        assert "timeout" not in posted[0]

    def test_request_timeout_wins(self, posted):
        # a long params timeout (e.g. for data downloads) must not keep
        # queries running on the server that the client gave up on
        manager = self.manager(params={"timeout": "12h"})
        manager.execute_sparql("ASK { ?s ?p ?o }", (6.0, 30.0))
        manager.execute_sparql("ASK { ?s ?p ?o }", None)
        assert [data["timeout"] for data in posted] == ["30000ms", "12h"]


def test_parse_qlever_duration():
    assert parse_qlever_duration("500ms") == 0.5
    assert parse_qlever_duration("30s") == 30
    assert parse_qlever_duration("5min") == 300
    assert parse_qlever_duration("12h") == 43200
    with pytest.raises(ValueError):
        parse_qlever_duration("30")


def test_qlever_message_for_forbidden(monkeypatch):
    response = Mock(status_code=403)
    response.json.return_value = {"exception": "User submitted timeout too high"}
    response.raise_for_status.side_effect = requests.HTTPError(response=response)
    monkeypatch.setattr(
        "grasp.sparql.execute.requests.post",
        Mock(return_value=response),
    )
    with pytest.raises(SparqlExecuteException, match="timeout too high"):
        execute("ASK { ?s ?p ?o }", "http://test", load_sparql_parser())


def test_credentials_hint_for_basic_auth_proxy(monkeypatch):
    response = Mock(status_code=401, text="<html>401</html>")
    response.json.side_effect = requests.JSONDecodeError("", "", 0)
    response.raise_for_status.side_effect = requests.HTTPError(response=response)
    monkeypatch.setattr(
        "grasp.sparql.execute.requests.post",
        Mock(return_value=response),
    )
    with pytest.raises(SparqlExecuteException, match="GRASP_BASICAUTH"):
        execute("ASK { ?s ?p ?o }", "http://test", load_sparql_parser())


@pytest.mark.usefixtures("get")
def test_graph_result_for_construct_and_describe(monkeypatch):
    accepted: list[str] = []

    def post(endpoint, headers, **kwargs):
        accepted.append(headers["Accept"])
        if headers["Accept"] == ResultFormat.NTRIPLES:
            return _FakeTriplesResponse("<http://ex/s> <http://ex/p> <http://ex/o> .\n")

        data = {
            "head": {"vars": ["s", "p", "o"]},
            "results": {"bindings": []},
        }
        return _FakeResponse(data)

    monkeypatch.setattr("grasp.sparql.execute.requests.post", post)
    manager = KgManager("test", endpoint="http://test")

    for sparql in [
        "CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o }",
        "DESCRIBE ?s WHERE { ?s ?p ?o }",
    ]:
        result = manager.execute_sparql(sparql)
        assert isinstance(result, GraphResult)
        assert len(result) == 1

    result = manager.execute_sparql("SELECT ?s ?p ?o WHERE { ?s ?p ?o }")
    assert not isinstance(result, GraphResult)
    assert accepted == [
        ResultFormat.NTRIPLES,
        ResultFormat.NTRIPLES,
        ResultFormat.JSON,
    ]
