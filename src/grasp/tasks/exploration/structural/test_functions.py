from types import SimpleNamespace

import pytest

from grasp.functions import FunctionCallException
from grasp.manager import KgManager
from grasp.manager.normalizer import Normalizer
from grasp.sparql.utils import load_iri_and_literal_parser
from grasp.tasks.exploration.structural.functions import (
    mark_explored,
    seed_index_name,
)


class Manager:
    # ex:c is in both the entity and the class index
    contents = {
        "entities": {"ex:e": "entity", "ex:c": "entity"},
        "classes": {"ex:c": "class"},
        "properties": {"ex:p": "property"},
    }

    def normalize(self, iri: str, index_name: str):
        return Normalizer().normalize(iri)

    def check_identifier(self, identifier: str, index_name: str) -> bool:
        return identifier in self.contents[index_name]

    def get_label(self, identifier: str, index_name: str) -> str | None:
        return self.contents[index_name].get(identifier)


def test_seed_index_name():
    manager = Manager()
    assert seed_index_name("ex:e", manager) == "entities"  # type: ignore
    assert seed_index_name("ex:c", manager) == "classes"  # type: ignore
    assert seed_index_name("ex:p", manager) == "properties"  # type: ignore
    assert seed_index_name("ex:x", manager) == "entities"  # type: ignore


def test_iri_label_prefers_classes():
    manager = Manager()
    assert KgManager.get_iri_label(manager, "ex:c") == "class"  # type: ignore
    assert KgManager.get_iri_label(manager, "ex:p") == "property"  # type: ignore
    assert KgManager.get_iri_label(manager, "ex:x") is None  # type: ignore


def test_mark_explored_twice():
    manager = SimpleNamespace(
        kg="ex",
        iri_literal_parser=load_iri_and_literal_parser(),
        prefixes={"ex": "http://example.org/"},
    )
    explored = {}
    mark_explored([manager], "ex", explored, "ex:a", False)  # type: ignore
    assert explored == {"ex": ["http://example.org/a"]}

    # also when written differently
    with pytest.raises(FunctionCallException, match="already explored"):
        mark_explored(
            [manager],  # type: ignore
            "ex",
            explored,
            "<http://example.org/a>",
            False,
        )
