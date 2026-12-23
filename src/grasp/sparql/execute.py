import math
import re
import time
from typing import Any, Iterator

import ijson
import requests
from grammar_utils.parse import LR1Parser  # type: ignore
from ijson.common import ObjectBuilder
from requests.exceptions import JSONDecodeError

from grasp.sparql.types import (
    AskResult,
    Binding,
    GraphResult,
    ResultFormat,
    SelectResult,
    Triple,
)
from grasp.sparql.utils import (
    READ_TIMEOUT,
    REQUEST_TIMEOUT,
    SparqlException,
    load_ntriples_parser,
    parse_string,
    query_type,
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


def json_rows(
    response: requests.Response,
    head: dict,
) -> Iterator[dict]:
    # the rows of a SPARQL JSON result, its variables and the boolean of an
    # ask result go to head
    class Stream:
        def __init__(self, response: requests.Response) -> None:
            self.stream = response.iter_content(chunk_size=None)

        def read(self, n: int) -> bytes:
            if n == 0:
                return b""

            return next(self.stream, b"")

    row_builder: ObjectBuilder | None = None
    row_depth = 0
    for prefix, event, value in ijson.parse(Stream(response)):
        if prefix == "head.vars.item" and event == "string":
            head["vars"].append(value)
            continue

        if prefix == "boolean" and event == "boolean":
            head["boolean"] = value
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


def ntriples_rows(
    sparql: str,
    response: requests.Response,
    parser: LR1Parser,
) -> Iterator[Triple]:
    # the distinct triples of an N-Triples result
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


def stream_result(
    sparql: str,
    response: requests.Response,
    result_format: ResultFormat = ResultFormat.JSON,
    ntriples_parser: LR1Parser | None = None,
    seconds: float | None = None,
    sparql_result_max_rows: int | None = None,
    truncate: bool = False,
) -> SelectResult | AskResult | GraphResult:
    head: dict = {"vars": []}
    match result_format:
        case ResultFormat.JSON:
            rows = json_rows(response, head)
        case ResultFormat.NTRIPLES:
            rows = ntriples_rows(
                sparql,
                response,
                ntriples_parser or load_ntriples_parser(),
            )

    start = time.monotonic()
    read: list = []
    complete = True
    try:
        for row in rows:
            if seconds and time.monotonic() - start > seconds:
                raise SparqlExecuteException(
                    f"Took longer than {seconds} seconds to read SPARQL result",
                    sparql,
                )

            if (
                sparql_result_max_rows is not None
                and len(read) >= sparql_result_max_rows
            ):
                if not truncate:
                    raise SparqlExecuteException(
                        f"SPARQL result exceeded {sparql_result_max_rows:,} rows",
                        sparql,
                    )

                # the rest of the result is not read
                complete = False
                break

            read.append(row)
    finally:
        response.close()

    if result_format == ResultFormat.NTRIPLES:
        return GraphResult(read, complete)
    elif "boolean" in head:
        return AskResult(head["boolean"])

    return SelectResult(head["vars"], read, complete)


# maximum timeouts in seconds by QLever endpoint
QLEVER_TIMEOUT_LIMITS: dict[str, float] = {}


def parse_qlever_duration(duration: str) -> float:
    match = re.fullmatch(r"(\d+)(ms|s|min|h)", duration)
    if match is None:
        raise ValueError(f"Invalid duration {duration}")
    return int(match[1]) * {"ms": 0.001, "s": 1, "min": 60, "h": 3600}[match[2]]


def qlever_timeout_limit(
    endpoint: str,
    headers: dict[str, str],
    auth: tuple[str, str] | None,
) -> float:
    # the maximum timeout QLever allows without an access token
    if endpoint in QLEVER_TIMEOUT_LIMITS:
        return QLEVER_TIMEOUT_LIMITS[endpoint]

    try:
        response = requests.get(
            endpoint,
            params={"cmd": "get-settings"},
            headers={"User-Agent": "grasp-rdf", **headers},
            auth=auth,
            timeout=5.0,
        )
    except requests.RequestException:
        return math.inf

    if response.status_code in (401, 403, 429) or response.status_code >= 500:
        # missing credentials or temporary problem, ask again next time
        return math.inf

    try:
        limit = parse_qlever_duration(response.json()["default-query-timeout"])
    except (ValueError, KeyError, TypeError):
        # not a QLever endpoint or a version without this setting
        limit = math.inf

    QLEVER_TIMEOUT_LIMITS[endpoint] = limit
    return limit


def backend_params(
    backend: str,
    request_timeout: float | tuple[float, float] | None,
    endpoint: str,
    headers: dict[str, str],
    params: dict[str, str],
    auth: tuple[str, str] | None,
) -> dict[str, str]:
    if backend == "qlever":
        if isinstance(request_timeout, tuple):
            request_timeout = request_timeout[1]
        if request_timeout is None:
            return {}
        # QLever rejects timeouts above its limit without an access token
        if "access-token" not in params and "Authorization" not in headers:
            limit = qlever_timeout_limit(endpoint, headers, auth)
            request_timeout = min(request_timeout, limit)
        # stops QLever from running queries we gave up on
        return {"timeout": f"{round(request_timeout * 1000)}ms"}

    return {}


def execute(
    sparql: str,
    endpoint: str,
    sparql_parser: LR1Parser,
    ntriples_parser: LR1Parser | None = None,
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
) -> SelectResult | AskResult | GraphResult:
    if headers is None:
        headers = {}
    if params is None:
        params = {}

    # construct and describe queries return a graph, read as n-triples
    if query_type(sparql, sparql_parser) in ("construct", "describe"):
        result_format = ResultFormat.NTRIPLES
    else:
        result_format = ResultFormat.JSON

    max_retries = max(0, max_retries)
    for i in range(max_retries + 1):
        try:
            response = requests.post(
                endpoint,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": result_format,
                    "User-Agent": "grasp-rdf",
                    **headers,
                },
                data={
                    **params,
                    # the request timeout wins over a timeout in params
                    **backend_params(
                        backend,
                        request_timeout,
                        endpoint,
                        headers,
                        params,
                        auth,
                    ),
                    "query": sparql,
                },
                timeout=request_timeout,
                auth=auth,
                stream=True,
                **kwargs,
            )

            response.raise_for_status()

            return stream_result(
                sparql,
                response,
                result_format,
                ntriples_parser,
                read_timeout,
                sparql_result_max_rows,
                truncate,
            )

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

            if status in (401, 403) and auth is None and qlever_ex is None:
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
