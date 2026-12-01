import time
from typing import Any, Iterator

import ijson
import requests
from grammar_utils.parse import LR1Parser  # type: ignore
from ijson.common import ObjectBuilder
from requests.exceptions import JSONDecodeError

from grasp.sparql.types import AskResult, Binding, SelectResult, Triple
from grasp.sparql.utils import (
    READ_TIMEOUT,
    REQUEST_TIMEOUT,
    SparqlException,
    parse_string,
)


class SparqlExecuteException(SparqlException):
    def __init__(
        self,
        message: str,
        query: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message, query)
        self.status_code = status_code

    @property
    def is_other_error(self) -> bool:
        return self.status_code is None

    @property
    def is_client_error(self) -> bool:
        return self.status_code is not None and int(self.status_code / 100) == 4

    @property
    def is_server_error(self) -> bool:
        return self.status_code is not None and int(self.status_code / 100) == 5


def read_rows[T](
    sparql: str,
    rows: Iterator[T],
    seconds: float | None = None,
    sparql_result_max_rows: int | None = None,
    truncate: bool = False,
) -> tuple[list[T], bool]:
    # the rows of a result up to the row limit, and whether they are complete
    start = time.monotonic()
    read: list[T] = []
    for row in rows:
        if seconds and time.monotonic() - start > seconds:
            raise SparqlExecuteException(
                f"Took longer than {seconds} seconds to read SPARQL result",
                sparql,
            )

        if sparql_result_max_rows is not None and len(read) >= sparql_result_max_rows:
            if truncate:
                # the rest of the result is not read
                return read, False

            raise SparqlExecuteException(
                f"SPARQL result exceeded {sparql_result_max_rows:,} rows",
                sparql,
            )

        read.append(row)

    return read, True


def stream_json(
    sparql: str,
    response: requests.Response,
    seconds: float | None = None,
    sparql_result_max_rows: int | None = None,
    truncate: bool = False,
) -> dict:
    class Stream:
        def __init__(self, response: requests.Response) -> None:
            self.stream = response.iter_content(chunk_size=None)

        def read(self, n: int) -> bytes:
            if n == 0:
                return b""

            return next(self.stream, b"")

    variables: list[str] = []
    boolean: list[bool] = []

    def rows() -> Iterator[dict]:
        row_builder: ObjectBuilder | None = None
        row_depth = 0
        for prefix, event, value in ijson.parse(Stream(response)):
            if prefix == "head.vars.item" and event == "string":
                variables.append(value)
                continue

            if prefix == "boolean" and event == "boolean":
                boolean.append(value)
                return

            if prefix == "results.bindings.item" and event == "start_map":
                row_builder = ObjectBuilder()
                row_builder.event(event, value)
                row_depth = 1
                continue

            if row_builder is None:
                continue

            row_builder.event(event, value)
            if event in ("start_map", "start_array"):
                row_depth += 1
            elif event in ("end_map", "end_array"):
                row_depth -= 1

            if row_depth == 0:
                yield row_builder.value  # type: ignore
                row_builder = None

    try:
        bindings, complete = read_rows(
            sparql,
            rows(),
            seconds,
            sparql_result_max_rows,
            truncate,
        )
    finally:
        response.close()

    if boolean:
        return {"boolean": boolean[0]}

    return {
        "head": {"vars": variables},
        "results": {"bindings": bindings},
        "complete": complete,
    }


def unescape_ntriples(value: str) -> str:
    # unicode-escape reads latin-1, so other characters are escaped first,
    # the grammar only lets N-Triples escapes through
    return value.encode("latin-1", "backslashreplace").decode("unicode-escape")


def ntriples_binding(term: dict) -> Binding:
    # a term of an N-Triples parse
    match term["name"]:
        case "IRIREF":
            return Binding("uri", unescape_ntriples(term["value"][1:-1]))
        case "BLANK_NODE_LABEL":
            return Binding("bnode", term["value"][2:])
        case "STRING_LITERAL_QUOTE":
            return Binding("literal", unescape_ntriples(term["value"][1:-1]))

    # literal with language tag or datatype
    string, *rest = term["children"]
    value = unescape_ntriples(string["value"][1:-1])
    if len(rest) == 1:
        return Binding("literal", value, lang=rest[0]["value"][1:])

    datatype = unescape_ntriples(rest[1]["value"][1:-1])
    return Binding("literal", value, datatype=datatype)


def stream_ntriples(
    sparql: str,
    response: requests.Response,
    parser: LR1Parser,
    seconds: float | None = None,
    sparql_result_max_rows: int | None = None,
    truncate: bool = False,
) -> tuple[list[Triple], bool]:
    # the distinct triples of an N-Triples result, and whether they are
    # complete
    def triples() -> Iterator[Triple]:
        seen = set()
        # line breaks within N-Triples terms are escaped
        for line in response.iter_lines(delimiter=b"\n"):
            line = line.decode().strip()
            if not line or line in seen:
                continue

            try:
                parse, _ = parse_string(
                    line,
                    parser,
                    collapse_single=True,
                    skip_empty=True,
                )
            except Exception as e:
                raise SparqlExecuteException(
                    f"Invalid N-Triples line in SPARQL result: {line}",
                    sparql,
                ) from e

            seen.add(line)
            subject, predicate, obj, _ = parse["children"]
            yield (
                ntriples_binding(subject),
                ntriples_binding(predicate),
                ntriples_binding(obj),
            )

    try:
        return read_rows(
            sparql,
            triples(),
            seconds,
            sparql_result_max_rows,
            truncate,
        )
    finally:
        response.close()


def backend_params(
    backend: str,
    request_timeout: float | tuple[float, float] | None,
) -> dict[str, str]:
    if backend == "qlever":
        if isinstance(request_timeout, tuple):
            request_timeout = request_timeout[1]
        if request_timeout is None:
            return {}
        # stops QLever from running queries we gave up on
        return {"timeout": f"{round(request_timeout * 1000)}ms"}

    return {}


def execute(
    sparql: str,
    endpoint: str,
    request_timeout: float | tuple[float, float] | None = REQUEST_TIMEOUT,
    read_timeout: float | None = READ_TIMEOUT,
    max_retries: int = 0,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    sparql_result_max_rows: int | None = None,
    auth: tuple[str, str] | None = None,
    backend: str = "other",
    truncate: bool = False,
    **kwargs: Any,
) -> SelectResult | AskResult:
    if headers is None:
        headers = {}
    if params is None:
        params = {}

    max_retries = max(0, max_retries)
    for i in range(max_retries + 1):
        try:
            response = requests.post(
                endpoint,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/sparql-results+json",
                    "User-Agent": "grasp-rdf",
                    **headers,
                },
                data={
                    **params,
                    # the request timeout wins over a timeout in params
                    **backend_params(backend, request_timeout),
                    "query": sparql,
                },
                timeout=request_timeout,
                auth=auth,
                stream=True,
                **kwargs,
            )

            response.raise_for_status()

            res = stream_json(
                sparql,
                response,
                read_timeout,
                sparql_result_max_rows,
                truncate,
            )
            if "boolean" in res:
                return AskResult(res["boolean"])

            result = SelectResult.from_json(res)
            result.complete = res["complete"]
            return result

        except SparqlExecuteException as e:
            # retry if not last retry
            if i < max_retries:
                continue

            raise e

        except requests.Timeout as e:
            # retry if not last retry
            if i < max_retries:
                continue

            # format timeout
            if request_timeout is None:
                timeout_fmt = ""
            elif isinstance(request_timeout, tuple):
                conn_tm, query_tm = request_timeout
                timeout_fmt = (
                    f" (connection_timeout={conn_tm}s, query_timeout={query_tm}s)"
                )
            else:
                timeout_fmt = f" (timeout={request_timeout}s)"

            raise SparqlExecuteException(
                f"SPARQL query timed out{timeout_fmt}", sparql
            ) from e

        except requests.RequestException as e:
            # try to get qlever exception
            status = None
            body = None
            qlever_ex = None
            if e.response is not None:
                status = e.response.status_code  # type: ignore
                try:
                    body = e.response.json()  # type: ignore
                    qlever_ex = body["exception"] if "exception" in body else None
                except JSONDecodeError:
                    body = e.response.text

            client_error = status and int(status / 100) == 4

            if status in (401, 403) and auth is None:
                # almost always a missing Basic Auth configuration, which is
                # not obvious from the bare status code
                raise SparqlExecuteException(
                    f"Endpoint {endpoint} requires authentication but no "
                    "credentials were sent, set GRASP_BASICAUTH_<KG>_USER "
                    "and GRASP_BASICAUTH_<KG>_PASSWD for the knowledge graph "
                    "in question",
                    sparql,
                    status_code=status,
                ) from e

            if status == 400 and auth is not None:
                # QLever rejects any Authorization header that is not a Bearer
                # token, so Basic Auth credentials meant for an authenticating
                # proxy in front of an endpoint turn into a confusing 400 as
                # soon as the endpoint is queried directly
                raise SparqlExecuteException(
                    f"Endpoint {endpoint} rejected the request with 400 while "
                    f"Basic Auth credentials were sent: {qlever_ex or body}; "
                    "if this endpoint does not require authentication, unset "
                    "GRASP_BASICAUTH_<KG>_USER and GRASP_BASICAUTH_<KG>_PASSWD "
                    "for the knowledge graph in question",
                    sparql,
                    status_code=status,
                ) from e

            # immediately return on client error
            if client_error and qlever_ex:
                raise SparqlExecuteException(
                    qlever_ex,
                    sparql,
                    status_code=status,
                ) from e
            elif client_error:
                raise SparqlExecuteException(
                    body if body else "Client error",
                    sparql,
                    status_code=status,
                ) from e
            # retry on server error if not last retry
            elif i < max_retries - 1:
                continue
            elif qlever_ex:
                raise SparqlExecuteException(
                    qlever_ex,
                    sparql,
                    status_code=status,
                ) from e
            else:
                raise SparqlExecuteException(
                    body if body else "Server error",
                    sparql,
                    status_code=status,
                ) from e

    raise SparqlExecuteException(
        f"Maximum retries reached ({max_retries})",
        sparql,
    )
