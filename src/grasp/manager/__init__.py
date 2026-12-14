import logging
import os
import sys
import time
from dataclasses import replace
from threading import RLock
from typing import Any, Iterable

from cachetools import LRUCache
from search_rdf import Data, EmbeddingIndex
from search_rdf.model import (
    OpenClipModel,
    SentenceTransformerModel,
    HuggingFaceImageModel,
)
from grasp.multimodal.audio import HuggingFaceAudioModel
from universal_ml_utils.logging import get_logger
from universal_ml_utils.ops import partition_by
from universal_ml_utils.table import generate_table

from grasp.configs import KgConfig, ShapeConfig, TypedIndexConfig
from grasp.manager.normalizer import Normalizer, WikidataPropertyNormalizer
from grasp.manager.utils import (
    EmbeddingModel,
    KgIndex,
    SearchIndex,
    format_index_meta,
    get_common_sparql_prefixes,
    load_embedding_model,
    load_index_description,
    load_info_sparql,
    load_kg_info,
    load_other_indices,
    merge_prefixes,
    try_load_search_index,
)
from grasp.search_params import resolve_index_search_params
from grasp.shapes import Shapes, load_shapes
from grasp.sparql.types import (
    KgItem,
    AskResult,
    Binding,
    GraphResult,
    Position,
    Selection,
    SelectResult,
    Row,
    STANDARD_INDEX_NAMES,
    iri_indices,
    TableColumn,
    TableRow,
    TableValue,
)
from grasp.sparql.execute import execute
from grasp.sparql.utils import (
    READ_TIMEOUT,
    REQUEST_TIMEOUT,
    SparqlException,
    ask_to_select,
    derive_constraint_query_from_sparql,
    find_longest_prefix,
    fix_prefixes,
    format_identifier,
    format_iri,
    format_literal,
    get_basic_auth,
    get_qlever_endpoint,
    load_iri_and_literal_parser,
    load_ntriples_parser,
    load_sparql_parser,
    prepare_identifier_for_sparql,
    prettify,
    query_type,
)
from grasp.utils import (
    clip,
    format_enumerate,
    format_prefixes,
    get_index_dir,
    ordered_unique,
)
from grasp.multimodal.functions import load
from grasp.multimodal.utils import (
    Modality,
    audio_base64_to_file,
    convert_base64_to_np_array,
)


SEARCH_CACHE_MAX_SIZE = int(os.getenv("GRASP_SEARCH_CACHE_MAX_SIZE", "1024"))
SEARCH_CACHE_MIN_MS = float(os.getenv("GRASP_SEARCH_CACHE_MIN_MS", "100"))


class KgManager:
    def __init__(
        self,
        kg: str,
        indices: dict[str, KgIndex] | None = None,
        prefixes: dict[str, str] | None = None,
        endpoint: str | None = None,
        description: str | None = None,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        auth: tuple[str, str] | None = None,
        backend: str = "qlever",
    ):
        self.kg = kg

        self.logger = get_logger(f"{self.kg.upper()} KG MANAGER")

        self.sparql_parser = load_sparql_parser()
        self.ntriples_parser = load_ntriples_parser()
        self.iri_literal_parser = load_iri_and_literal_parser()

        self.prefixes, _, self.kg_prefixes = merge_prefixes(
            get_common_sparql_prefixes(),
            prefixes or {},
            self.logger,
        )

        self.disable_info_retrieval = False
        self.endpoint = endpoint or get_qlever_endpoint(self.kg)
        self.indices = indices or {}
        self.description = description
        self.headers = headers or {}
        self.params = params or {}
        # credentials are looked up per knowledge graph, so managers for
        # different KGs in the same process never share them
        self.auth = auth or get_basic_auth(self.kg)
        self.backend = backend

        self.embedding_models: dict[str, EmbeddingModel] = {}
        self.shapes: Shapes | None = None
        self.shape_config: ShapeConfig | None = None
        self.max_image_dimension: int = 1024

        self.search_cache = LRUCache(maxsize=SEARCH_CACHE_MAX_SIZE)
        self.search_lock = RLock()

    def load_models(
        self,
        models: dict[str, EmbeddingModel] | None = None,
        embedding_model: str | None = None,
        clip_model: str | None = None,
    ) -> dict[str, EmbeddingModel]:
        if models is None:
            models = {}

        for idx in self.indices.values():
            models = load_embedding_model(idx.index, models)

        self.embedding_models = models

        if clip_model:
            self.clip_model = OpenClipModel(clip_model)
        else:
            self.clip_model = None

        return models

    def set_info_retrieval(self, enable: bool) -> None:
        self.disable_info_retrieval = not enable

    def prettify(
        self,
        sparql: str,
        indent: int = 2,
        is_prefix: bool = False,
    ) -> str:
        return prettify(sparql, self.sparql_parser, indent, is_prefix)

    def execute_sparql(
        self,
        sparql: str,
        request_timeout: float | tuple[float, float] | None = REQUEST_TIMEOUT,
        read_timeout: float | None = READ_TIMEOUT,
        max_retries: int = 0,
        force_select_result: bool = False,
        sparql_result_max_rows: int | None = None,
        truncate: bool = False,
    ) -> SelectResult | AskResult | GraphResult:
        if force_select_result:
            # ask_to_select returns None if sparql is not an ask query
            sparql = ask_to_select(sparql, self.sparql_parser) or sparql

        sparql = self.fix_prefixes(sparql)

        self.logger.debug(f"Executing SPARQL query against {self.endpoint}:\n{sparql}")
        return execute(
            sparql,
            self.endpoint,
            self.sparql_parser,
            self.ntriples_parser,
            request_timeout,
            read_timeout,
            max_retries,
            self.headers,
            self.params,
            sparql_result_max_rows,
            self.auth,
            self.backend,
            truncate,
        )

    def table_value(self, binding: Binding) -> TableValue:
        value = TableValue(binding.typ, binding.value, binding.datatype, binding.lang)
        if binding.typ == "uri":
            value.short_identifier = self.format_iri(binding.value)
            value.label = self.get_iri_label(binding.value)
        return value

    def sparql_result_table(
        self,
        result: SelectResult | GraphResult,
        show_top_rows: int = 5,
        show_bottom_rows: int = 5,
        show_left_columns: int = 5,
        show_right_columns: int = 5,
        column_names: list[str] | None = None,
    ) -> tuple[list[TableColumn | None], list[TableRow | None]]:
        # shown columns and rows of a result, with None for omitted ones;
        # rows keep the values of all columns
        assert column_names is None or len(column_names) == result.num_columns, (
            f"Expected {result.num_columns:,} column names"
        )
        assert show_top_rows or show_bottom_rows, "At least one row must be shown"
        assert show_left_columns or show_right_columns, (
            "At least one column must be shown"
        )

        column_names = column_names or result.variables
        columns: list[TableColumn | None] = [
            TableColumn(var, name) for var, name in zip(result.variables, column_names)
        ]
        left_end = min(show_left_columns, result.num_columns)
        right_start = result.num_columns - show_right_columns
        if right_start > left_end:
            columns = columns[:left_end] + [None] + columns[right_start:]

        def table_row(row: Row) -> TableRow:
            return {var: self.table_value(val) for var, val in row.items()}

        top_end = min(show_top_rows, result.num_rows)
        bottom_start = max(result.num_rows - show_bottom_rows, top_end)

        rows: list[TableRow | None] = [
            table_row(row) for row in result.rows(end=top_end)
        ]

        if bottom_start > top_end:
            rows.append(None)

        rows.extend(
            table_row(row) for row in result.rows(bottom_start, result.num_rows)
        )
        return columns, rows

    def format_table_value(
        self,
        value: TableValue | None,
        clip_literals: bool = True,
    ) -> str:
        if value is None:
            return ""

        binding = value.binding()
        if value.type == "uri":
            short = value.short_identifier or self.format_iri(value.value)
            if value.label is None:
                return short
            return f"{clip(value.label)} ({short})"

        elif value.type == "literal":
            if clip_literals:
                binding = replace(binding, value=clip(binding.value))
            return self.format_literal(binding.identifier())

        return binding.identifier()

    def format_sparql_table(
        self,
        columns: list[TableColumn | None],
        rows: list[TableRow | None],
        clip_literals: bool = True,
    ) -> str:
        # generate a nicely formatted table, with ... for omitted rows and
        # columns
        def format_row(row: TableRow | None) -> list[str]:
            if row is None:
                return ["..."] * len(columns)

            return [
                "..."
                if col is None
                else self.format_table_value(row.get(col.variable), clip_literals)
                for col in columns
            ]

        return generate_table(
            [format_row(row) for row in rows],
            [[col.name if col is not None else "..." for col in columns]],
            alignments=["left"] * len(columns),
            max_column_width=sys.maxsize,
        )

    def format_sparql_result_summary(
        self,
        result: SelectResult | GraphResult,
        show_top_rows: int = 5,
        show_bottom_rows: int = 5,
        show_left_columns: int = 5,
        show_right_columns: int = 5,
        time: float | None = None,
    ) -> str:
        tmf = ""
        if time is not None:
            tmf = f" in {time:.2f}s"

        comp = "" if result.complete else "more than "
        formatted = (
            f"Got {comp}{result.num_rows:,} row{'s' * (result.num_rows != 1)} and "
            f"{result.num_columns:,} column{'s' * (result.num_columns != 1)}{tmf}"
        )

        showing = []

        if result.num_columns - show_right_columns > show_left_columns:
            # columns restricted
            show_columns = []
            if show_left_columns:
                show_columns.append(f"first {show_left_columns}")
            if show_right_columns:
                show_columns.append(f"last {show_right_columns}")

            showing.append(f"the {' and '.join(show_columns)} columns")

        if result.num_rows - show_bottom_rows > show_top_rows:
            # rows restricted
            show_rows = []
            if show_top_rows:
                show_rows.append(f"first {show_top_rows}")
            if show_bottom_rows:
                show_rows.append(f"last {show_bottom_rows}")

            showing.append(f"the {' and '.join(show_rows)} rows")

        if showing and result.num_rows:
            formatted += ", showing " + " and ".join(showing) + " below"

        return formatted

    def find_longest_prefix(self, iri: str) -> tuple[str, str] | None:
        return find_longest_prefix(iri, self.prefixes)

    def format_identifier(
        self,
        identifier: str,
        base_uri: str | None = None,
        wrap: bool = False,
    ) -> str:
        return format_identifier(
            identifier,
            self.iri_literal_parser,
            self.prefixes,
            base_uri,
            wrap,
        )

    def format_iri(
        self,
        iri: str,
        base_uri: str | None = None,
        wrap: bool = False,
    ) -> str:
        return format_iri(
            iri,
            self.iri_literal_parser,
            self.prefixes,
            base_uri,
            wrap,
        )

    def format_literal(
        self,
        literal: str,
        base_uri: str | None = None,
    ) -> str:
        return format_literal(
            literal,
            self.iri_literal_parser,
            self.prefixes,
            base_uri,
        )

    def fix_prefixes(
        self,
        sparql: str,
        remove_known: bool = False,
        sort: bool = False,
    ) -> str:
        return fix_prefixes(
            sparql,
            self.sparql_parser,
            self.iri_literal_parser,
            self.prefixes,
            remove_known,
            sort,
        )

    def get(self, name: str) -> KgIndex:
        if name not in self.indices:
            raise ValueError(f"Index '{name}' not found")
        return self.indices[name]

    def get_index(self, name: str) -> SearchIndex:
        return self.get(name).index

    def get_data(self, name: str) -> Data:
        return self.get(name).data

    def try_get(self, name: str) -> KgIndex | None:
        return self.indices.get(name)

    def get_normalizer(self, name: str) -> Normalizer:
        index = self.try_get(name)
        if index is None or index.normalizer is None:
            return Normalizer()
        else:
            return index.normalizer

    def try_get_data(self, name: str) -> Data | None:
        index = self.try_get(name)
        if index is None:
            return None
        return index.data

    def get_info_sparql(self, name: str) -> str | None:
        index = self.try_get(name)
        if index is None:
            return None
        return index.info_sparql

    @property
    def index_names(self) -> list[str]:
        return sorted(self.indices)

    def normalize(
        self,
        identifier: str,
        index_name: str,
    ) -> tuple[str, str | None] | None:
        return self.get_normalizer(index_name).normalize(identifier)

    def denormalize(
        self,
        identifier: str,
        index_name: str,
        variant: str | None = None,
    ) -> str | None:
        return self.get_normalizer(index_name).denormalize(identifier, variant)

    def check_identifier(
        self,
        identifier: str,
        index_name: str,
    ) -> bool:
        data = self.try_get_data(index_name)
        if data is None:
            return False
        return data.id_from_identifier(identifier) is not None

    def get_label(
        self,
        identifier: str,
        index_name: str,
    ) -> str | None:
        data = self.try_get_data(index_name)
        if data is None:
            return None

        norm = self.normalize(identifier, index_name)
        if norm is not None:
            identifier = norm[0]

        id = data.id_from_identifier(identifier)
        if id is None:
            return None

        return data.main_field(id) or data.field(id, 0)

    def get_iri_label(self, identifier: str) -> str | None:
        for kind in iri_indices():
            label = self.get_label(identifier, kind.index_name)
            if label is not None:
                return label
        return None

    def build_kg_item_with_info(
        self,
        identifier: str,
        info: dict | None = None,
        variants: list[str] | None = None,
        matched_via: str | None = None,
    ) -> KgItem:
        if info is None:
            info = {}

        # extract needed data from info dict
        label = info.get("label")
        aliases = info.get("alias", [])
        other = info.get("other", [])

        return self.build_kg_item(
            identifier,
            label,
            aliases,
            other,
            variants,
            matched_via,
        )

    def build_kg_item(
        self,
        identifier: str,
        label: str | None = None,
        aliases: list[str] | None = None,
        other: list[str] | None = None,
        variants: list[str] | None = None,
        matched_via: str | None = None,
    ) -> KgItem:
        # preprocess some fields
        if variants is not None:
            variants = ordered_unique(variants)

        if aliases is not None:
            aliases = ordered_unique(aliases, filter=lambda alias: alias != label)

        if other is not None:
            other = ordered_unique(other)

        return KgItem(
            identifier=identifier,
            short_identifier=self.format_identifier(identifier),
            label=label,
            variants=variants,
            aliases=aliases or [],
            infos=other or [],
            matched_label=matched_via,
        )

    @staticmethod
    def get_embedding_model_key(index: EmbeddingIndex) -> str:
        assert index.model is not None, "Embedding index must have model metadata"
        provider = index.provider or "sentence-transformer"
        return f"{provider}/{index.model}"

    def embed_query(
        self,
        index: EmbeddingIndex,
        query: str,
        modality: Modality,
        models: dict[str, EmbeddingModel],
    ) -> list[float]:
        model_key = self.get_embedding_model_key(index)
        model = models[model_key]

        if modality == Modality.TEXT:
            if isinstance(model, SentenceTransformerModel):
                return model.embed([query])[0].tolist()
            elif isinstance(model, OpenClipModel):
                return model.embed_text([query])[0].tolist()
            elif isinstance(model, HuggingFaceAudioModel):
                return model.embed_text([query])[0].tolist()
            else:
                raise ValueError(f"Unsupported embedding model type: {type(model)} for modality: {modality}")

        elif modality == Modality.IMAGE:
            image_payload = load(query, modality, self.max_image_dimension)
            image = convert_base64_to_np_array(image_payload["image_url"]["url"])
            if isinstance(model, OpenClipModel):
                return model.embed_image([image])[0].tolist()
            elif isinstance(model, HuggingFaceImageModel):
                return model.embed([image])[0].tolist()
            else:
                raise ValueError(f"Unsupported embedding model type: {type(model)} for modality: {modality}")

        elif modality == Modality.AUDIO:
            if not isinstance(model, HuggingFaceAudioModel):
                raise ValueError(f"Model {model_key} does not support audio queries")
            audio_payload = load(query, modality, self.max_image_dimension)
            data = audio_payload["input_audio"]["data"]
            format = audio_payload["input_audio"]["format"]
            tmp_path = audio_base64_to_file(data, suffix=f".{format}")
            try:
                return model.embed_audio([tmp_path])[0].tolist()
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            raise ValueError(
                f"Unsupported querytype '{modality}'"
            )

    def search_index(
        self,
        index_name: str,
        query: str | None = None,
        k: int = 10,
        identifier_map: dict[str, list[str]] | None = None,
        query_type: Modality = Modality.TEXT,
    ) -> list[KgItem]:
        start = time.monotonic()
        cache_key = None
        if identifier_map is None:
            cache_key = (index_name, query, k, query_type)
            with self.search_lock:
                if cache_key in self.search_cache:
                    self.logger.debug(f"Cache hit for search with key {cache_key}")
                    return self.search_cache[cache_key]

        kg_index = self.get(index_name)
        index = kg_index.index
        data = kg_index.data
        normalizer = self.get_normalizer(index_name)

        field_map = {}
        score_map = {}

        if query is None:
            if identifier_map is None:
                identifiers = [data.identifier(id) or "" for id in range(k)]
            else:
                identifiers = sorted(
                    identifier_map,
                    key=lambda ident: data.id_from_identifier(ident) or len(data),
                )[:k]
        else:
            kwargs = self.search_kwargs(kg_index, query, query_type)

            if identifier_map is None:
                allow_ids = None
            else:
                allow_ids = set()
                for identifier in identifier_map:
                    id = data.id_from_identifier(identifier)
                    if id is not None:
                        allow_ids.add(id)

            identifiers = []
            for id, field, score in index.search(k=k, allow_ids=allow_ids, **kwargs):
                identifier = data.identifier(id)
                assert identifier is not None, "should not happen"
                identifiers.append(identifier)
                field_map[identifier] = data.field(id, field)
                score_map[identifier] = score

        info_sparql = self.get_info_sparql(index_name)
        infos = self.get_info_for_identifiers(identifiers, info_sparql, data)

        kg_items = []
        for identifier in identifiers:
            if identifier_map is not None:
                variants = identifier_map.get(identifier)
            else:
                variants = normalizer.default_variants()

            matched_via = field_map.get(identifier)

            kg_item = self.build_kg_item_with_info(
                identifier,
                infos.get(identifier, {}),
                variants,
                matched_via,
            )
            kg_item.score = score_map.get(identifier)
            kg_items.append(kg_item)

        end = time.monotonic()
        time_ms = (end - start) * 1000
        # only cache queries that took longer than a certain
        # threshold to only cache expensive ones
        if cache_key is not None and time_ms >= SEARCH_CACHE_MIN_MS:
            with self.search_lock:
                self.search_cache[cache_key] = kg_items

        return kg_items

    def search_kwargs(
        self,
        kg_index: KgIndex,
        query: str,
        query_type: str = "text",
    ) -> dict[str, Any]:
        kwargs = {}
        if kg_index.index.index_type == "embedding":
            assert isinstance(kg_index.index, EmbeddingIndex)
            kwargs["embedding"] = self.embed_query(
                kg_index.index, query, query_type, self.embedding_models
            )
        else:
            kwargs["query"] = query

        if kg_index.search_params is not None:
            kwargs.update(kg_index.search_params.search_kwargs())

        return kwargs

    def rank_identifiers(
        self,
        index_name: str,
        query: str,
        identifiers: Iterable[str],
    ) -> list[str]:
        # the given identifiers found in the index, best match first,
        # without retrieving their infos
        kg_index = self.get(index_name)
        allow_ids = {
            id
            for identifier in identifiers
            if (id := kg_index.data.id_from_identifier(identifier)) is not None
        }
        if not allow_ids:
            return []

        return [
            kg_index.data.identifier(id) or ""
            for id, _, _ in kg_index.index.search(
                k=len(allow_ids),
                allow_ids=allow_ids,
                **self.search_kwargs(kg_index, query),
            )
        ]

    def get_candidate_ids(
        self,
        index_name: str,
        sparql: str,
        max_candidates: int | None = None,
        request_timeout: float | tuple[float, float] | None = REQUEST_TIMEOUT,
        read_timeout: float | None = READ_TIMEOUT,
        max_retries: int = 0,
    ) -> dict[str, list[str]]:
        identifiers = self.get_candidate_identifiers(
            sparql,
            max_candidates,
            request_timeout,
            read_timeout,
            max_retries,
        )
        return self.map_candidate_identifiers(index_name, identifiers)

    # identifiers from a single column SELECT query, to be mapped to one or
    # more indices with map_candidate_identifiers
    def get_candidate_identifiers(
        self,
        sparql: str,
        max_candidates: int | None = None,
        request_timeout: float | tuple[float, float] | None = REQUEST_TIMEOUT,
        read_timeout: float | None = READ_TIMEOUT,
        max_retries: int = 0,
    ) -> list[str]:
        typ = query_type(sparql, self.sparql_parser)
        if typ != "select":
            raise SparqlException("SPARQL query is not a SELECT query", sparql)

        self.logger.debug(f"Getting candidate identifiers with {sparql}")
        result = self.execute_sparql(sparql, request_timeout, read_timeout, max_retries)

        if not isinstance(result, SelectResult):
            raise SparqlException("SPARQL query is not a SELECT query", sparql)
        if result.num_columns != 1:
            raise SparqlException("SPARQL query must return a single column", sparql)
        if max_candidates is not None and len(result) > max_candidates:
            raise SparqlException(
                f"Got more than the maximum supported number of "
                f"candidates ({max_candidates:,})",
                sparql,
            )

        if self.logger.isEnabledFor(logging.DEBUG):
            table = self.format_sparql_table(*self.sparql_result_table(result))
            self.logger.debug(f"Got {len(result):,} candidate identifiers:\n{table}")

        return [
            binding.identifier()
            for bindings in result.bindings()
            if (binding := next(iter(bindings), None)) is not None
        ]

    # identifiers found in the index, normalized, with their variants
    def map_candidate_identifiers(
        self,
        index_name: str,
        identifiers: Iterable[str],
    ) -> dict[str, list[str]]:
        normalizer = self.get_normalizer(index_name)
        data = self.get_data(index_name)

        identifier_map: dict[str, list[str]] = {}
        for identifier in identifiers:
            norm = normalizer.normalize(identifier)
            if norm is not None:
                normalized_iri, variant = norm
                if data.id_from_identifier(normalized_iri) is not None:
                    if normalized_iri not in identifier_map:
                        identifier_map[normalized_iri] = []
                    if variant is not None:
                        identifier_map[normalized_iri].append(variant)
                    continue

            # direct match fallback
            if (
                data.id_from_identifier(identifier) is not None
                and identifier not in identifier_map
            ):
                identifier_map[identifier] = []

        return identifier_map

    def retrieve_info_for_identifiers(
        self,
        identifiers: Iterable[str],
        info_sparql: str,
    ) -> dict[str, dict]:
        info = {}

        try:
            assert "{IDS}" in info_sparql, (
                "SPARQL must contain {IDS} placeholder for identifiers"
            )
            info_sparql = info_sparql.replace(
                "{IDS}",
                " ".join(
                    prepare_identifier_for_sparql(identifier, self.iri_literal_parser)
                    for identifier in identifiers
                ),
            )
            self.logger.debug(f"Retrieving infos with SPARQL:\n{info_sparql}")
            result = self.execute_sparql(
                info_sparql,
                # set info timeouts to something shorter than usual
                request_timeout=(4.0, 6.0),
                read_timeout=6.0,
            )
            assert isinstance(result, SelectResult) and result.num_columns == 3, (
                "Expected a SELECT query with three columns for info SPARQL"
            )
            id_var = result.variables[0]
            text_var = result.variables[1]
            type_var = result.variables[2]
            for row in result.rows():
                assert id_var in row, "Identifier column not found in result row"
                assert row[id_var].typ in ("uri", "literal")
                assert row[text_var].typ == "literal"
                assert row[type_var].typ == "literal"

                identifier = row[id_var].identifier()
                if identifier not in info:
                    info[identifier] = {}

                typ = row[type_var].value
                assert typ in {"label", "alias", "info", "other"}
                if typ == "label":
                    # only keep one label
                    info[identifier]["label"] = row[text_var].value
                    continue
                elif typ == "info":
                    # for backwards compatibility
                    typ = "other"

                # keep list for other types
                if typ not in info[identifier]:
                    info[identifier][typ] = []

                text = row[text_var].value
                info[identifier][typ].append(text)

        except Exception as e:
            self.logger.warning(
                "Failed to retrieve info for identifiers using "
                f"info sparql: {e}\n\nSPARQL:\n{info_sparql}"
            )

        return info

    def get_info_for_identifiers_from_index(
        self,
        identifiers: Iterable[str],
        index_name: str,
    ) -> dict[str, dict]:
        info_sparql = self.get_info_sparql(index_name)
        data = self.try_get_data(index_name)
        return self.get_info_for_identifiers(identifiers, info_sparql, data)

    def get_info_for_identifiers(
        self,
        identifiers: Iterable[str],
        info_sparql: None | str = None,
        data: None | Data = None,
    ) -> dict[str, dict]:
        # try live SPARQL first
        if info_sparql is not None and not self.disable_info_retrieval:
            info = self.retrieve_info_for_identifiers(identifiers, info_sparql)
        else:
            info = {}

        if data is None:
            return info

        # try and fill up remaining from local data
        for identifier in identifiers:
            id = data.id_from_identifier(identifier)
            if id is None:
                continue

            current_info = info.get(identifier, {})

            if not current_info.get("label"):
                current_info["label"] = data.main_field(id)

            if not current_info.get("alias"):
                current_info["alias"] = data.fields(id)

            info[identifier] = current_info

        return info

    def derive_constraint_query_from_sparql(
        self,
        sparql: str,
        limit: int | None = None,
    ) -> tuple[str | None, Position]:
        return derive_constraint_query_from_sparql(
            sparql,
            self.sparql_parser,
            limit,
        )

    def format_selections(self, selections: list[Selection]) -> str:
        # import here to avoid a circular import
        from grasp.functions import format_selection_groups, selection_groups

        return format_selection_groups(selection_groups(selections))


DEFAULT_DESCRIPTIONS = {
    "entities": "Entities indexed by their labels and synonyms",
    "properties": "Properties indexed by their labels, synonyms, and IRIs",
    "literals": "Free-floating literal values (e.g., enumerable string values "
    "used as objects which are not entity-associated labels)",
    "classes": "Classes indexed by their labels, synonyms, and IRIs",
}


def try_load_index(
    kg: str,
    index_name: str,
    index_cfg: TypedIndexConfig,
    logger: logging.Logger | None = None,
) -> KgIndex | None:
    index_dir = os.path.join(get_index_dir(kg), index_name)

    index = try_load_search_index(index_dir, index_cfg.type, logger)
    if index is None:
        return None

    description = load_index_description(index_dir, logger)
    info_sparql = load_info_sparql(index_dir, logger)

    if index_name == "properties" and kg.startswith("wikidata"):
        normalizer = WikidataPropertyNormalizer()
    else:
        normalizer = None

    # the configured type can be auto, so use the type the index resolved to
    search_params = resolve_index_search_params(
        index.index_type,
        os.path.join(index_dir, index.index_type),
        index_cfg.params,
        name=index_name,
        logger=logger,
    )

    return KgIndex(
        description=description
        or DEFAULT_DESCRIPTIONS.get(index_name, "No description available"),
        index=index,
        data=index.data(),
        info_sparql=info_sparql,
        normalizer=normalizer,
        search_params=search_params,
    )


def load_kg_manager(cfg: KgConfig, skip_indices: bool = False) -> KgManager:
    logger = get_logger(f"{cfg.kg.upper()} KG MANAGER LOADER")

    info = load_kg_info(cfg.kg, logger)
    if cfg.info is not None:
        logger.info(
            f"Existing knowledge graph info:\n{info.model_dump_json(indent=2)}\n\n"
            f"Overwriting with info set in config:\n{cfg.info.model_dump_json(exclude_unset=True, indent=2)}"
        )
        info = info.model_copy(update=cfg.info.model_dump(exclude_unset=True))

    indices: dict[str, KgIndex] = {}

    if skip_indices:
        logger.info("Skipping loading of indices")
        return KgManager(cfg.kg, indices, **info.model_dump())

    for name in STANDARD_INDEX_NAMES:
        index_cfg = getattr(cfg, name)
        if index_cfg is None:
            continue

        index = try_load_index(cfg.kg, name, index_cfg, logger)
        if index is not None:
            indices[name] = index

    others = load_other_indices(cfg.kg, cfg.indices, logger)
    for name, index in others.items():
        if name in indices:
            logger.warning(
                f"Index '{name}' already loaded as a default index, skipping "
                f"custom index with the same name"
            )
            continue

        indices[name] = index

    manager = KgManager(cfg.kg, indices, **info.model_dump())
    manager.shape_config = cfg.shapes
    if cfg.shapes is not None:
        manager.shapes = load_shapes(
            os.path.join(get_index_dir(cfg.kg), "shapes"),
            cfg.shapes.cache_size,
        )
    return manager


class UnknownKgError(ValueError):
    pass


def split_managers(
    managers: list[KgManager],
    kg: str,
) -> tuple[KgManager, list[KgManager]]:
    # the manager of the knowledge graph and the others
    found, others = partition_by(managers, lambda m: m.kg == kg)
    if not found:
        raise UnknownKgError(f"Unknown knowledge graph {kg}")
    elif len(found) > 1:
        raise ValueError(f"Multiple managers found for knowledge graph {kg}")
    return found[0], others


def find_manager(managers: list[KgManager], kg: str) -> KgManager:
    return split_managers(managers, kg)[0]


def format_shapes(shapes: Shapes) -> str:
    desc = shapes.description or "Class shapes derived from the knowledge graph."
    return f"**Class shapes**\n{desc}"


def format_kgs(
    managers: list[KgManager],
    notes: dict[str, list[str]],
    example_indices: "dict[str, Any] | None" = None,
) -> str:
    return "\n\n".join(
        format_kg(
            manager,
            notes.get(manager.kg),
            example_index=example_indices.get(manager.kg)
            if example_indices is not None
            else None,
        )
        for manager in managers
    )


def format_kg(
    manager: KgManager,
    notes: list[str] | None = None,
    example_index: "Any | None" = None,
) -> str:
    head = f"### {manager.kg}"
    if manager.description:
        head += f"\n{manager.description}"
    head += f"\n\nEndpoint: `{manager.endpoint}`"

    parts = [head]

    indices = []
    for name in manager.index_names:
        index = manager.get(name)
        indices.append(
            f'"{name}" index ({format_index_meta(index.index)}): {index.description}'
        )
    if example_index is not None and example_index.description:
        indices.append(
            f'"examples" index ({format_index_meta(example_index.index)}): {example_index.description}'
        )
    if indices:
        parts.append("**Search indices**\n" + "\n".join(indices))

    if manager.shapes is not None:
        parts.append(format_shapes(manager.shapes))

    if manager.kg_prefixes:
        parts.append(
            "**SPARQL prefixes**\n" + format_prefixes(manager.kg_prefixes, bullet="")
        )

    if notes:
        parts.append("**Notes**\n" + format_enumerate(notes))

    return "\n\n".join(parts)
