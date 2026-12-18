from pydantic import BaseModel, Field

from grasp.function_args import Iri
from grasp.functions import (
    format_bnode_error,
    format_iri_or_literal_error,
    parse_iri_or_literal,
)
from grasp.manager import KgManager, find_manager
from grasp.model import FunctionDefinition
from grasp.sparql.types import iri_indices
from grasp.sparql.types import format_kg_item
from grasp.tasks.exploration.functions import (
    note_function_definitions as base_note_function_definitions,
)
from grasp.utils import FunctionCallException, format_enumerate


class MarkExploredArgs(BaseModel):
    kg: str = Field(
        description="The knowledge graph of the seed to mark as explored",
    )
    iri: Iri = Field(description="The IRI of the seed to mark as explored")


class ShowExploredArgs(BaseModel):
    kg: str = Field(
        description="The knowledge graph for which to show explored seeds",
    )
    page: int = Field(
        description="Page number (1-indexed) for paginating results "
        "(default should be 1)",
    )


def note_function_definitions(managers: list[KgManager]) -> list[FunctionDefinition]:
    kgs = [manager.kg for manager in managers]
    functions = base_note_function_definitions(managers, general=False)
    functions.extend(
        [
            FunctionDefinition(
                "mark_explored",
                "Mark an IRI as the seed for this exploration round. "
                "Exactly one seed must be marked per round.",
                MarkExploredArgs,
                {"kg": kgs},
            ),
            FunctionDefinition(
                "show_explored",
                "Show previously explored seeds, most recent first.",
                ShowExploredArgs,
                {"kg": kgs},
            ),
        ]
    )
    return functions


def mark_explored(
    managers: list[KgManager],
    kg: str,
    explored: dict[str, list[str]],
    iri: str,
    explored_this_round: bool,
) -> str:
    if explored_this_round:
        raise FunctionCallException("A seed was already marked as explored this round")

    manager = find_manager(managers, kg)
    ver_iri = parse_iri_or_literal(iri, manager.iri_literal_parser, manager.prefixes)
    if ver_iri is not None and ver_iri.typ == "bnode":
        raise FunctionCallException(format_bnode_error(iri))
    if ver_iri is None or ver_iri.typ != "uri":
        raise FunctionCallException(format_iri_or_literal_error(iri))

    kg_explored = explored.setdefault(kg, [])
    if ver_iri.identifier() in kg_explored:
        raise FunctionCallException(
            "This seed was already explored in a previous round"
        )

    kg_explored.append(ver_iri.identifier())
    return f'Marked "{iri}" as explored'


def show_explored(
    managers: list[KgManager],
    kg: str,
    explored: dict[str, list[str]],
    page: int,
    k: int,
) -> str:
    if page < 1:
        raise FunctionCallException("Page number must be at least 1")

    kg_explored = explored.get(kg, [])
    if not kg_explored:
        return "None"

    total_pages = (len(kg_explored) + k - 1) // k
    if page > total_pages:
        raise FunctionCallException(f"Page number exceeds maximum page {total_pages}")

    # most recent first
    kg_explored = list(reversed(kg_explored))

    start = (page - 1) * k
    end = page * k
    page_items = kg_explored[start:end]

    header = f"Most recently explored seeds (page {page} of {total_pages}):\n"

    manager = find_manager(managers, kg)

    # group seeds by the first index containing them (entities otherwise)
    # to batch-fetch their infos
    groups: dict[str, list[str]] = {}
    for iri in page_items:
        groups.setdefault(seed_index_name(iri, manager), []).append(iri)

    infos: dict[str, dict] = {}
    for idx, ids in groups.items():
        if ids:
            infos.update(manager.get_info_for_identifiers_from_index(ids, idx))

    items = []
    for iri in page_items:
        item = manager.build_kg_item_with_info(iri, infos.get(iri))
        items.append(format_kg_item(item.trim()))

    return header + format_enumerate(items, start=start)


def seed_index_name(iri: str, manager: KgManager) -> str:
    for kind in iri_indices():
        norm = manager.normalize(iri, kind.index_name)
        if norm is not None and manager.check_identifier(norm[0], kind.index_name):
            return kind.index_name
    return "entities"
