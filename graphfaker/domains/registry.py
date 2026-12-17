"""Domain registry.

A domain is a kind of graph GraphFaker knows how to make: the social graph,
a bank with fraud, later a supply chain or a claims network. Every domain has
the same shape, so the CLI, the docs and third-party packages can treat them
alike:

* ``name``: what you type on the command line.
* ``options``: a pydantic model listing the knobs and their defaults.
* ``generate(seed, workers, **options)``: returns a :class:`GraphRun`.
* ``generate_to`` (optional): the same graph written to a directory as it is
  made, for a pack that can make more than fits in memory.
* ``schema`` (optional): for domains that are just a :class:`GraphSchema`
  preset, the function that builds it.
* ``process`` (optional): a :class:`~graphfaker.schema.process.ProcessSpec`
  saying what the entities do over time, for a pack that declares one.
* ``patterns`` (optional): a
  :class:`~graphfaker.schema.patterns.PatternCatalog` of the shapes the pack
  injects, for a pack that injects any.
* ``ontology`` (optional): the :class:`~graphfaker.schema.ontology.Ontology`
  the pack's graphs conform to, and ``check``, the pack's own conformance
  check if it adds rules to the ontology's shape check.

Built-in domains register themselves when ``graphfaker.domains`` is
imported. Other packages register through the ``graphfaker.domains`` entry
point group; each entry point must resolve to a :class:`Domain` instance.
See ``docs/adding-a-domain.md``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel

from graphfaker.engine.run import GraphRun, Manifest
from graphfaker.logger import logger
from graphfaker.schema.graph import GraphSchema
from graphfaker.schema.ontology import Conformance, Ontology
from graphfaker.schema.patterns import PatternCatalog
from graphfaker.schema.process import ProcessSpec

ENTRY_POINT_GROUP = "graphfaker.domains"


@dataclass(frozen=True)
class Domain:
    name: str
    summary: str
    generate: Callable[..., GraphRun]
    options: type[BaseModel] | None = None
    #: ``generate_to(directory, seed=, workers=, force=, **options)``, which
    #: is what ``graphfaker generate <name> --low-memory`` runs.
    generate_to: Callable[..., Manifest] | None = None
    schema: Callable[..., GraphSchema] | None = None
    #: Shown at the top of ``graphfaker schema <name>``: what the schema does
    #: and does not cover, for a domain whose edges come from code.
    schema_note: str | None = None
    #: The ordinary process the pack runs, for a domain that declares one.
    #: The schema says what the entities are; this says what they do, and
    #: ``graphfaker schema <name>`` prints both.
    process: ProcessSpec | None = None
    #: The shapes the pack injects, for a domain that injects any. The
    #: coverage report needs it to say what a run *failed* to produce, which
    #: the truth tables alone cannot: they only hold what happened.
    patterns: PatternCatalog | None = None
    #: What the pack's graphs mean: classes, relationships, attributes and
    #: their alignments. ``graphfaker ontology <name>`` exports it.
    ontology: Callable[[], Ontology] | None = None
    #: Validates a graph against the ontology and the pack's own rules.
    #: Defaults to the ontology's shape check.
    check: Callable[..., Conformance] | None = None

    def conformance(self, tables: Any) -> Conformance:
        """Check ``tables`` (a ``GraphTables``) against the pack's ontology."""
        if self.check is not None:
            return self.check(tables)
        if self.ontology is None:
            raise ValueError(f"domain {self.name!r} declares no ontology")
        return self.ontology().check(tables)

    def run(self, seed: int | None = None, workers: int = 1, **options: Any) -> GraphRun:
        """Validate ``options`` against the options model, then generate."""
        if self.options is not None:
            options = self.options(**options).model_dump()
        return self.generate(seed=seed, workers=workers, **options)

    def run_to(
        self, directory: str | Path, seed: int | None = None, workers: int = 1, force: bool = False, **options: Any
    ) -> Manifest:
        """Like :meth:`run`, but written to ``directory`` as it is made."""
        if self.generate_to is None:
            raise ValueError(f"domain {self.name!r} cannot be generated straight to disk")
        if self.options is not None:
            options = self.options(**options).model_dump()
        return self.generate_to(directory, seed=seed, workers=workers, force=force, **options)

    def describe_options(self) -> list[tuple[str, str, Any]]:
        """``(name, type, default)`` for each option, for ``--help`` and docs."""
        if self.options is None:
            return []
        rows = []
        for name, field in self.options.model_fields.items():
            rows.append((name, _describe_type(field.annotation), field.default))
        return rows


def _describe_type(annotation: Any) -> str:
    """``Literal["a", "b"]`` -> ``a | b``; ``int | None`` -> ``int | None``; else the name."""
    if get_origin(annotation) is Literal:
        return " | ".join(str(v) for v in get_args(annotation))
    if hasattr(annotation, "__name__"):
        return annotation.__name__
    return str(annotation).replace("typing.", "")


_BUILTIN: dict[str, Domain] = {}


def register(domain: Domain) -> Domain:
    if domain.name in _BUILTIN and _BUILTIN[domain.name] is not domain:
        raise ValueError(f"a domain named {domain.name!r} is already registered")
    _BUILTIN[domain.name] = domain
    return domain


def _plugins() -> dict[str, Domain]:
    found: dict[str, Domain] = {}
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        try:
            domain = entry.load()
        except Exception as exc:
            logger.warning("domain plugin %s failed to load: %s", entry.name, exc)
            continue
        if not isinstance(domain, Domain):
            logger.warning("domain plugin %s is not a Domain instance; skipped", entry.name)
            continue
        found[domain.name] = domain
    return found


def available() -> dict[str, Domain]:
    """Built-in domains plus any installed plugins, by name."""
    return {**_plugins(), **_BUILTIN}


def get(name: str) -> Domain:
    domains = available()
    if name not in domains:
        raise KeyError(f"unknown domain {name!r}; available: {', '.join(sorted(domains))}")
    return domains[name]
