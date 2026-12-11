"""Ontologies: what a domain's graph means, and a check that it says so.

A :class:`~graphfaker.schema.graph.GraphSchema` says how to *draw* nodes. An
:class:`Ontology` says what the drawn graph *is*: which classes exist and
what they specialise, which relationships may join which classes and how
many times, what every attribute's type and allowed values are, and how all
of it aligns with the vocabularies the rest of the world uses (Biolink,
schema.org, OBO). It is declarative, so it can be exported (OWL in Turtle,
JSON) and loaded where the data goes, and it is executable:
:meth:`Ontology.check` validates generated tables against it the way a
SHACL shapes graph validates RDF.

The property-graph sinks give every relationship type one pair of endpoint
labels, so two hierarchies (diseases, protein classes) cannot share one
``SUBCLASS_OF``. A predicate says what it *means* with ``semantics``, and
the export turns every ``subclass_of`` predicate into ``rdfs:subClassOf``
whatever the property graph calls it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from graphfaker.backends.tables import ID, SOURCE, TARGET, GraphTables

Datatype = Literal["string", "integer", "float", "boolean", "string_list"]
Cardinality = Literal["many_to_many", "many_to_one", "one_to_many", "one_to_one"]
MappingRelation = Literal["exact", "close", "broad", "narrow", "related"]

#: Prefixes every export declares. A domain adds its own.
STANDARD_PREFIXES = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "dcterms": "http://purl.org/dc/terms/",
    "biolink": "https://w3id.org/biolink/vocab/",
    "schema": "https://schema.org/",
}
XSD = {"string": "xsd:string", "integer": "xsd:integer", "float": "xsd:double", "boolean": "xsd:boolean", "string_list": "xsd:string"}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Mapping(_Model):
    """An alignment with an outside vocabulary, as a SKOS mapping."""

    curie: str
    relation: MappingRelation = "close"


class AttributeSpec(_Model):
    name: str
    datatype: Datatype
    description: str = ""
    #: Null is a violation when true.
    required: bool = True
    enum: list[Any] | None = None
    minimum: float | None = None
    maximum: float | None = None
    unit: str | None = None


class ClassSpec(_Model):
    name: str
    description: str = ""
    #: The class this one specialises, inside this ontology.
    parent: str | None = None
    #: An upper-level class: no node table carries it.
    abstract: bool = False
    #: A class whose instances are themselves terms of a taxonomy (a
    #: disease, a protein class). The export writes each instance as an OWL
    #: class, so a generated hierarchy opens in Protégé like any ontology.
    concept: bool = False
    mappings: list[Mapping] = Field(default_factory=list)
    #: Where real data of this class would get its identifiers (HGNC,
    #: MONDO...). A note for whoever maps real data in, not an identifier.
    identifier_space: str | None = None
    id_prefix: str | None = None
    attributes: list[AttributeSpec] = Field(default_factory=list)


class PredicateSpec(_Model):
    name: str
    description: str = ""
    domain: str
    range: str
    cardinality: Cardinality = "many_to_many"
    #: Every instance of the domain has at least this many.
    source_min: int = Field(default=0, ge=0)
    #: Every instance of the range has at least this many.
    target_min: int = Field(default=0, ge=0)
    #: Stored once per pair, in either direction; never a self-loop.
    symmetric: bool = False
    transitive: bool = False
    #: Following it never returns to where it started.
    acyclic: bool = False
    semantics: Literal["relation", "subclass_of"] = "relation"
    mappings: list[Mapping] = Field(default_factory=list)
    attributes: list[AttributeSpec] = Field(default_factory=list)


class Ontology(_Model):
    name: str
    version: str = "1"
    description: str = ""
    #: IRIs are minted under this. A URN by default, so nothing claims a
    #: domain name it does not own.
    base_iri: str
    prefix: str
    prefixes: dict[str, str] = Field(default_factory=dict)
    classes: list[ClassSpec]
    predicates: list[PredicateSpec]

    @model_validator(mode="after")
    def _consistent(self) -> Ontology:
        names = [c.name for c in self.classes]
        if len(set(names)) != len(names):
            raise ValueError("duplicate class names")
        known = set(names)
        for c in self.classes:
            if c.parent is not None and c.parent not in known:
                raise ValueError(f"class {c.name}: unknown parent {c.parent}")
        for p in self.predicates:
            for end in (p.domain, p.range):
                if end not in known:
                    raise ValueError(f"predicate {p.name}: unknown class {end}")
            if p.symmetric and p.domain != p.range:
                raise ValueError(f"predicate {p.name}: symmetric needs domain == range")
        if len({p.name for p in self.predicates}) != len(self.predicates):
            raise ValueError("duplicate predicate names")
        return self

    # ---------------------------------------------------------------- lookups

    def cls(self, name: str) -> ClassSpec:
        return next(c for c in self.classes if c.name == name)

    def predicate(self, name: str) -> PredicateSpec:
        return next(p for p in self.predicates if p.name == name)

    @property
    def concrete(self) -> list[ClassSpec]:
        return [c for c in self.classes if not c.abstract]

    def ancestors(self, name: str) -> list[str]:
        out, at = [], self.cls(name).parent
        while at is not None:
            out.append(at)
            at = self.cls(at).parent
        return out

    def is_a(self, name: str, ancestor: str) -> bool:
        return name == ancestor or ancestor in self.ancestors(name)

    # ---------------------------------------------------------------- checking

    def check(self, tables: GraphTables) -> Conformance:
        """Validate tables against the ontology. Every rule that fails is a
        :class:`Violation` naming the class or predicate and a few examples."""
        return _check(self, tables)

    # ---------------------------------------------------------------- export

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    def to_turtle(self, tables: GraphTables | None = None) -> str:
        """OWL 2 in Turtle. With ``tables``, the instances of concept classes
        are written as classes too, with their hierarchy."""
        return _turtle(self, tables)


# ------------------------------------------------------------------ checking


class Violation(_Model):
    rule: str
    subject: str
    message: str
    count: int
    examples: list[str] = Field(default_factory=list)


class Conformance(_Model):
    ontology: str
    checks: int
    violations: list[Violation]

    @property
    def ok(self) -> bool:
        return not self.violations

    def summary(self) -> str:
        head = f"{'PASS' if self.ok else 'FAIL'}: {self.checks - len(self.violations)}/{self.checks} ontology checks ({self.ontology})"
        lines = [head]
        for v in self.violations:
            shown = f" e.g. {', '.join(v.examples)}" if v.examples else ""
            lines.append(f"  {v.rule:<14} {v.subject}: {v.message} ({v.count}){shown}")
        return "\n".join(lines)


class _Checker:
    def __init__(self, ontology: str) -> None:
        self.ontology = ontology
        self.checks = 0
        self.violations: list[Violation] = []

    def expect(self, ok: bool, rule: str, subject: str, message: str, count: int = 1, examples: Iterable[Any] = ()) -> None:
        self.checks += 1
        if not ok:
            self.violations.append(
                Violation(rule=rule, subject=subject, message=message, count=count, examples=[str(e) for e in list(examples)[:3]])
            )


def _dtype_ok(dtype: pl.DataType, datatype: Datatype) -> bool:
    if dtype == pl.Null:
        return True
    if datatype == "string":
        return dtype == pl.String
    if datatype == "integer":
        return dtype.is_integer()
    if datatype == "float":
        return dtype.is_float() or dtype.is_integer()
    if datatype == "boolean":
        return dtype == pl.Boolean
    if datatype == "string_list":
        return isinstance(dtype, pl.List) and dtype.inner == pl.String
    return False


def _check_attributes(chk: _Checker, subject: str, frame: pl.DataFrame, specs: list[AttributeSpec], fixed: set[str]) -> None:
    declared = {a.name for a in specs}
    extra = [c for c in frame.columns if c not in declared and c not in fixed]
    chk.expect(not extra, "undeclared", subject, "columns not in the ontology", len(extra), extra)
    for a in specs:
        where = f"{subject}.{a.name}"
        if a.name not in frame.columns:
            chk.expect(not a.required, "missing", where, "required attribute absent")
            continue
        col = frame[a.name]
        chk.expect(_dtype_ok(col.dtype, a.datatype), "datatype", where, f"is {col.dtype}, declared {a.datatype}")
        values = col.drop_nulls()
        if a.required:
            chk.expect(col.null_count() == 0, "required", where, "nulls in a required attribute", col.null_count())
        if a.enum is not None and values.len():
            bad = values.filter(~values.is_in(a.enum)).unique()
            chk.expect(bad.len() == 0, "enum", where, "values outside the declared set", bad.len(), bad.to_list())
        if (a.minimum is not None or a.maximum is not None) and values.len() and col.dtype.is_numeric():
            low = a.minimum if a.minimum is not None else -np.inf
            high = a.maximum if a.maximum is not None else np.inf
            bad = values.filter((values < low) | (values > high))
            chk.expect(bad.len() == 0, "range", where, f"outside [{a.minimum}, {a.maximum}]", bad.len(), bad.head(3).to_list())


def _cycle_members(sources: list[str], targets: list[str]) -> list[str]:
    """Nodes left after repeatedly removing nodes with no incoming edge:
    empty exactly when the graph is acyclic (Kahn)."""
    indeg: dict[str, int] = {}
    out: dict[str, list[str]] = {}
    for s, t in zip(sources, targets, strict=True):
        out.setdefault(s, []).append(t)
        indeg[t] = indeg.get(t, 0) + 1
        indeg.setdefault(s, 0)
    queue = [n for n, d in indeg.items() if d == 0]
    while queue:
        n = queue.pop()
        for t in out.get(n, ()):
            indeg[t] -= 1
            if indeg[t] == 0:
                queue.append(t)
    return [n for n, d in indeg.items() if d > 0]


def _check(onto: Ontology, tables: GraphTables) -> Conformance:
    chk = _Checker(onto.name)
    concrete = {c.name for c in onto.concrete}

    labels = set(tables.nodes)
    chk.expect(labels <= concrete, "class", "nodes", "node labels the ontology does not declare", len(labels - concrete), sorted(labels - concrete))
    chk.expect(concrete <= labels, "class", "nodes", "declared classes with no node table", len(concrete - labels), sorted(concrete - labels))

    seen_ids: set[str] = set()
    ids: dict[str, set[str]] = {}
    for label, frame in tables.nodes.items():
        if label not in concrete:
            continue
        spec = onto.cls(label)
        node_ids = frame[ID]
        chk.expect(node_ids.n_unique() == frame.height, "identity", label, "duplicate ids", frame.height - node_ids.n_unique())
        if spec.id_prefix:
            bad = node_ids.filter(~node_ids.str.starts_with(spec.id_prefix + "_"))
            chk.expect(bad.len() == 0, "identity", label, f"ids without the prefix {spec.id_prefix}_", bad.len(), bad.head(3).to_list())
        own = set(node_ids.to_list())
        clash = own & seen_ids
        chk.expect(not clash, "identity", label, "ids shared with another class", len(clash), sorted(clash)[:3])
        seen_ids |= own
        ids[label] = own
        _check_attributes(chk, label, frame, spec.attributes, {ID})

    declared = {p.name for p in onto.predicates}
    rels = set(tables.edges)
    chk.expect(rels <= declared, "predicate", "edges", "relationship types the ontology does not declare", len(rels - declared), sorted(rels - declared))
    chk.expect(declared <= rels, "predicate", "edges", "declared predicates with no edge table", len(declared - rels), sorted(declared - rels))

    for name, frame in tables.edges.items():
        if name not in declared:
            continue
        p = onto.predicate(name)
        src, dst = frame[SOURCE], frame[TARGET]
        for end, column in ((p.domain, src), (p.range, dst)):
            members = ids.get(end, set())
            bad = column.filter(~column.is_in(list(members))) if members else column
            chk.expect(bad.len() == 0, "endpoint", name, f"{'source' if column is src else 'target'} not a {end}", bad.len(), bad.head(3).to_list())
        pairs = frame.select([SOURCE, TARGET])
        dupes = int(pairs.is_duplicated().sum())
        chk.expect(dupes == 0, "unique", name, "the same pair more than once", dupes)
        if p.cardinality in ("many_to_one", "one_to_one"):
            multi = src.value_counts().filter(pl.col("count") > 1)
            chk.expect(multi.height == 0, "cardinality", name, "sources with more than one", multi.height, multi[SOURCE].head(3).to_list())
        if p.cardinality in ("one_to_many", "one_to_one"):
            multi = dst.value_counts().filter(pl.col("count") > 1)
            chk.expect(multi.height == 0, "cardinality", name, "targets with more than one", multi.height, multi[TARGET].head(3).to_list())
        if p.source_min and p.domain in ids:
            missing = ids[p.domain] - set(src.to_list())
            chk.expect(not missing, "min_count", name, f"{p.domain} nodes with fewer than {p.source_min}", len(missing), sorted(missing)[:3])
        if p.target_min and p.range in ids:
            missing = ids[p.range] - set(dst.to_list())
            chk.expect(not missing, "min_count", name, f"{p.range} nodes with fewer than {p.target_min} incoming", len(missing), sorted(missing)[:3])
        if p.symmetric or p.acyclic:
            loops = frame.filter(pl.col(SOURCE) == pl.col(TARGET))
            chk.expect(loops.height == 0, "self_loop", name, "self-loops", loops.height, loops[SOURCE].head(3).to_list())
        if p.symmetric:
            reverse = pairs.join(pairs.rename({SOURCE: TARGET, TARGET: SOURCE}), on=[SOURCE, TARGET]).filter(pl.col(SOURCE) != pl.col(TARGET))
            chk.expect(reverse.height == 0, "symmetric", name, "stored in both directions", reverse.height // 2)
        if p.acyclic:
            cyclic = _cycle_members(src.to_list(), dst.to_list())
            chk.expect(not cyclic, "acyclic", name, "nodes on a cycle", len(cyclic), cyclic[:3])
        _check_attributes(chk, name, frame, p.attributes, {SOURCE, TARGET})

    return Conformance(ontology=onto.name, checks=chk.checks, violations=chk.violations)


# ------------------------------------------------------------------ export


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return f'"{str(value).lower()}"^^xsd:boolean'
    if isinstance(value, (int, np.integer)):
        return f'"{int(value)}"^^xsd:integer'
    if isinstance(value, (float, np.floating)):
        return f'"{float(value)!r}"^^xsd:double'
    text = str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return f'"{text}"'


_SKOS = {"exact": "skos:exactMatch", "close": "skos:closeMatch", "broad": "skos:broadMatch", "narrow": "skos:narrowMatch", "related": "skos:relatedMatch"}


def _mapping_lines(mappings: list[Mapping]) -> list[str]:
    return [f"    {_SKOS[m.relation]} {m.curie}" for m in mappings if not m.curie.startswith("rdfs:")]


def _range(a: AttributeSpec) -> str:
    base = XSD[a.datatype]
    if a.enum is not None:
        return "[ a rdfs:Datatype ; owl:oneOf ( " + " ".join(_literal(v) for v in a.enum) + " ) ]"
    facets = []
    if a.minimum is not None:
        facets.append(f"[ xsd:minInclusive {_literal(a.minimum if a.datatype == 'float' else int(a.minimum))} ]")
    if a.maximum is not None:
        facets.append(f"[ xsd:maxInclusive {_literal(a.maximum if a.datatype == 'float' else int(a.maximum))} ]")
    if facets:
        return f"[ a rdfs:Datatype ; owl:onDatatype {base} ; owl:withRestrictions ( {' '.join(facets)} ) ]"
    return base


def _block(subject: str, lines: list[str]) -> str:
    return subject + "\n" + " ;\n".join(lines) + " .\n"


def _turtle(onto: Ontology, tables: GraphTables | None) -> str:
    p = onto.prefix
    out = [f"@prefix {k}: <{v}> ." for k, v in {**STANDARD_PREFIXES, **onto.prefixes, p: onto.base_iri}.items()]
    out.append("")
    out.append(
        _block(
            f"<{onto.base_iri.rstrip(':/#')}>",
            [
                "    a owl:Ontology",
                f"    rdfs:label {_literal(onto.name)}",
                f"    owl:versionInfo {_literal(onto.version)}",
                f"    dcterms:description {_literal(onto.description)}",
            ],
        )
    )
    out.append("# ---- classes")
    for c in onto.classes:
        lines = ["    a owl:Class", f"    rdfs:label {_literal(c.name)}"]
        if c.description:
            lines.append(f"    rdfs:comment {_literal(c.description)}")
        if c.parent:
            lines.append(f"    rdfs:subClassOf {p}:{c.parent}")
        if c.identifier_space:
            lines.append(f"    {p}:identifierSpace {_literal(c.identifier_space)}")
        lines += _mapping_lines(c.mappings)
        out.append(_block(f"{p}:{c.name}", lines))
        for a in c.attributes:
            attr = [
                "    a owl:DatatypeProperty",
                f"    rdfs:label {_literal(a.name)}",
                f"    rdfs:domain {p}:{c.name}",
                f"    rdfs:range {_range(a)}",
            ]
            if a.description:
                attr.append(f"    rdfs:comment {_literal(a.description)}")
            if a.unit:
                attr.append(f"    {p}:unit {_literal(a.unit)}")
            out.append(_block(f"{p}:{c.name}.{a.name}", attr))

    out.append("# ---- relationships")
    for r in onto.predicates:
        kinds = ["owl:ObjectProperty"]
        if r.symmetric:
            kinds.append("owl:SymmetricProperty")
        if r.transitive:
            kinds.append("owl:TransitiveProperty")
        if r.cardinality in ("many_to_one", "one_to_one"):
            kinds.append("owl:FunctionalProperty")
        if r.cardinality in ("one_to_many", "one_to_one"):
            kinds.append("owl:InverseFunctionalProperty")
        lines = [
            f"    a {', '.join(kinds)}",
            f"    rdfs:label {_literal(r.name)}",
            f"    rdfs:domain {p}:{r.domain}",
            f"    rdfs:range {p}:{r.range}",
        ]
        if r.description:
            lines.append(f"    rdfs:comment {_literal(r.description)}")
        if r.semantics == "subclass_of":
            lines.append(f"    {p}:semantics {_literal('rdfs:subClassOf')}")
        lines += _mapping_lines(r.mappings)
        out.append(_block(f"{p}:{r.name}", lines))
        for a in r.attributes:
            attr = [
                "    a owl:AnnotationProperty",
                f"    rdfs:label {_literal(a.name)}",
                f"    rdfs:comment {_literal(f'Attribute of the {r.name} relationship. ' + a.description)}",
                f"    rdfs:range {XSD[a.datatype]}",
            ]
            out.append(_block(f"{p}:{r.name}.{a.name}", attr))

    out.append("# ---- annotation properties")
    for name, comment in (("identifierSpace", "Where real data of this class gets its identifiers."), ("unit", "Unit of an attribute."), ("semantics", "What a relationship means in RDF terms.")):
        out.append(_block(f"{p}:{name}", ["    a owl:AnnotationProperty", f"    rdfs:comment {_literal(comment)}"]))

    if tables is not None:
        out.append("# ---- terms: the instances of concept classes, as classes")
        concept = {c.name for c in onto.classes if c.concept and c.name in tables.nodes}
        parents: dict[str, list[str]] = {}
        for r in onto.predicates:
            if r.semantics == "subclass_of" and r.domain in concept and r.range in concept and r.name in tables.edges:
                frame = tables.edges[r.name]
                for s, t in zip(frame[SOURCE].to_list(), frame[TARGET].to_list(), strict=True):
                    parents.setdefault(s, []).append(t)
        for label in sorted(concept):
            frame = tables.nodes[label]
            names = frame["name"].to_list() if "name" in frame.columns else frame[ID].to_list()
            for node, name in zip(frame[ID].to_list(), names, strict=True):
                lines = ["    a owl:Class", f"    rdfs:label {_literal(name)}", f"    rdfs:subClassOf {p}:{label}"]
                lines += [f"    rdfs:subClassOf {p}:{parent}" for parent in parents.get(node, [])]
                out.append(_block(f"{p}:{node}", lines))
    return "\n".join(out)
