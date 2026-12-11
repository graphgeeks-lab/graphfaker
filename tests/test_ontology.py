"""Ontologies: the declaration, the conformance check, and the export.

A checker that has only ever said PASS proves nothing, so most of these
break a valid graph on purpose and expect the specific rule to fire.
"""

from __future__ import annotations

import polars as pl
import pytest
from typer.testing import CliRunner

from graphfaker.backends.tables import ID, SOURCE, TARGET, GraphTables
from graphfaker.cli import app
from graphfaker.domains import get
from graphfaker.domains.pharma import check_ontology, generate, ontology
from graphfaker.domains.pharma.entities import MODALITIES, PROTEIN_CLASS_TREE, PROTEIN_CLASSES
from graphfaker.schema.ontology import AttributeSpec, ClassSpec, Ontology, PredicateSpec

runner = CliRunner()


@pytest.fixture(scope="module")
def run():
    return generate(scale=0.02, hardness="high", seed=21)


def _with(tables: GraphTables, nodes=None, edges=None) -> GraphTables:
    return GraphTables(nodes={**tables.nodes, **(nodes or {})}, edges={**tables.edges, **(edges or {})})


def _rules(result) -> set[tuple[str, str]]:
    return {(v.rule, v.subject) for v in result.violations}


# ------------------------------------------------------------------ the declaration


def test_every_generated_graph_conforms():
    for hardness in ("low", "medium", "high"):
        for seed in (1, 2):
            result = check_ontology(generate(scale=0.02, hardness=hardness, seed=seed))
            assert result.ok, result.summary()
            assert result.checks > 200


def test_the_ontology_declares_exactly_what_the_pack_produces(run):
    onto = ontology()
    assert {c.name for c in onto.concrete} == set(run.tables.nodes)
    assert {p.name for p in onto.predicates} == set(run.tables.edges)
    for c in onto.concrete:
        assert onto.is_a(c.name, "NamedThing"), c.name
        assert c.identifier_space, f"{c.name} says nothing about real identifiers"


def test_enumerations_come_from_the_generator(run):
    onto = ontology()
    attr = {a.name: a for a in onto.cls("Gene").attributes}
    assert attr["protein_class"].enum == PROTEIN_CLASSES
    assert {a.name: a for a in onto.cls("Compound").attributes}["modality"].enum == MODALITIES
    # Every class a gene can have is a node of the protein classification.
    assert set(PROTEIN_CLASSES) <= set(PROTEIN_CLASS_TREE)


def test_taxonomies_are_in_the_graph(run):
    n, e = run.tables.nodes, run.tables.edges
    assert e["IN_AREA"].height == n["Disease"].height
    assert e["HAS_PROTEIN_CLASS"].height == n["Gene"].height
    parents = dict(zip(e["IS_A"][SOURCE].to_list(), e["IS_A"][TARGET].to_list(), strict=True))
    assert parents["pc_kinase"] == "pc_enzyme" and parents["pc_gpcr"] == "pc_membrane_receptor"


def test_a_malformed_ontology_is_refused():
    with pytest.raises(ValueError, match="unknown class"):
        Ontology(name="x", base_iri="urn:x:", prefix="x", classes=[ClassSpec(name="A")],
                 predicates=[PredicateSpec(name="R", domain="A", range="B")])
    with pytest.raises(ValueError, match="symmetric"):
        Ontology(name="x", base_iri="urn:x:", prefix="x", classes=[ClassSpec(name="A"), ClassSpec(name="B")],
                 predicates=[PredicateSpec(name="R", domain="A", range="B", symmetric=True)])


# ------------------------------------------------------------------ the check fires


def test_undeclared_labels_columns_and_relationships(run):
    t = run.tables
    broken = _with(
        t,
        nodes={"Alien": pl.DataFrame({ID: ["x_1"]}), "Gene": t.nodes["Gene"].with_columns(pl.lit(1).alias("is_driver"))},
        edges={"KNOWS": pl.DataFrame({SOURCE: ["gene_0"], TARGET: ["gene_1"]})},
    )
    rules = _rules(check_ontology(broken))
    assert ("class", "nodes") in rules
    assert ("undeclared", "Gene") in rules
    assert ("predicate", "edges") in rules


def test_types_enums_ranges_and_nulls(run):
    g = run.tables.nodes["Gene"]
    c = run.tables.nodes["Compound"]
    broken = _with(
        run.tables,
        nodes={
            "Gene": g.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(pl.lit("lipid")).otherwise(pl.col("protein_class")).alias("protein_class")),
            "Compound": c.with_columns(
                (pl.col("max_phase") + 5).alias("max_phase"),
                pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("modality")).alias("modality"),
                pl.col("logp").cast(pl.String),
            ),
        },
    )
    rules = _rules(check_ontology(broken))
    assert ("enum", "Gene.protein_class") in rules
    assert ("range", "Compound.max_phase") in rules
    assert ("required", "Compound.modality") in rules
    assert ("datatype", "Compound.logp") in rules


def test_endpoints_cardinality_and_minimum_counts(run):
    e = run.tables.edges
    broken = _with(
        run.tables,
        edges={
            # A trial testing a gene; a disease with two parents; a gene with
            # no protein class; a compound with no developer.
            "TESTS": e["TESTS"].with_columns(pl.lit("gene_0").alias(TARGET)),
            "SUBCLASS_OF": pl.concat([e["SUBCLASS_OF"], e["SUBCLASS_OF"].head(1).with_columns(pl.lit("dis_0").alias(TARGET))]),
            "HAS_PROTEIN_CLASS": e["HAS_PROTEIN_CLASS"].slice(1),
            "DEVELOPS": e["DEVELOPS"].slice(1),
        },
    )
    rules = _rules(check_ontology(broken))
    assert ("endpoint", "TESTS") in rules
    assert ("cardinality", "SUBCLASS_OF") in rules
    assert ("min_count", "HAS_PROTEIN_CLASS") in rules
    assert ("min_count", "DEVELOPS") in rules


def test_symmetry_and_cycles(run):
    e = run.tables.edges
    ppi = e["INTERACTS_WITH"]
    reversed_one = ppi.head(1).select([pl.col(TARGET).alias(SOURCE), pl.col(SOURCE).alias(TARGET), "confidence", "method"])
    first = e["SUBCLASS_OF"].row(0, named=True)
    cycle = pl.DataFrame({SOURCE: [first[TARGET]], TARGET: [first[SOURCE]]})
    sub = e["SUBCLASS_OF"].filter(pl.col(SOURCE) != first[TARGET])
    broken = _with(run.tables, edges={"INTERACTS_WITH": pl.concat([ppi, reversed_one]), "SUBCLASS_OF": pl.concat([sub, cycle])})
    rules = _rules(check_ontology(broken))
    assert ("symmetric", "INTERACTS_WITH") in rules
    assert ("acyclic", "SUBCLASS_OF") in rules


def test_domain_rules(run):
    n, e = run.tables.nodes, run.tables.edges
    gene0 = n["Gene"][ID][0]
    wrong_class = "pc_kinase" if n["Gene"]["protein_class"][0] != "kinase" else "pc_gpcr"
    broken = _with(
        run.tables,
        edges={"HAS_PROTEIN_CLASS": e["HAS_PROTEIN_CLASS"].with_columns(
            pl.when(pl.col(SOURCE) == gene0).then(pl.lit(wrong_class)).otherwise(pl.col(TARGET)).alias(TARGET))},
        nodes={"Trial": n["Trial"].with_columns(pl.lit("recruiting").alias("status"))},
    )
    rules = _rules(check_ontology(broken))
    assert ("rule", "HAS_PROTEIN_CLASS") in rules
    assert ("rule", "Trial") in rules


def test_a_generic_ontology_checks_without_a_domain():
    onto = Ontology(
        name="tiny",
        base_iri="urn:tiny:",
        prefix="t",
        classes=[ClassSpec(name="A", attributes=[AttributeSpec(name="n", datatype="integer", minimum=0)])],
        predicates=[PredicateSpec(name="R", domain="A", range="A", acyclic=True)],
    )
    good = GraphTables(nodes={"A": pl.DataFrame({ID: ["a", "b"], "n": [1, 2]})}, edges={"R": pl.DataFrame({SOURCE: ["a"], TARGET: ["b"]})})
    assert onto.check(good).ok
    bad = GraphTables(nodes={"A": pl.DataFrame({ID: ["a", "b"], "n": [1, -2]})}, edges={"R": pl.DataFrame({SOURCE: ["a", "b"], TARGET: ["b", "a"]})})
    assert _rules(onto.check(bad)) >= {("range", "A.n"), ("acyclic", "R")}


# ------------------------------------------------------------------ export


def test_turtle_is_valid_owl_with_the_taxonomies(run):
    rdflib = pytest.importorskip("rdflib")
    from rdflib.namespace import OWL, RDF, RDFS

    g = rdflib.Graph()
    g.parse(data=ontology().to_turtle(run.tables), format="turtle")
    P = rdflib.Namespace("urn:graphfaker:pharma:")
    assert (P.Gene, RDFS.subClassOf, P.BiologicalEntity) in g
    assert (P.INTERACTS_WITH, RDF.type, OWL.SymmetricProperty) in g
    assert (P.SUBCLASS_OF, RDF.type, OWL.TransitiveProperty) in g
    assert (P.pc_kinase, RDFS.subClassOf, P.pc_enzyme) in g
    sub = run.tables.edges["SUBCLASS_OF"].row(0, named=True)
    assert (P[sub[SOURCE]], RDFS.subClassOf, P[sub[TARGET]]) in g
    area = run.tables.edges["IN_AREA"].row(0, named=True)
    assert (P[area[SOURCE]], RDFS.subClassOf, P[area[TARGET]]) in g


def test_turtle_escapes_text():
    onto = Ontology(name='a "quoted"\nname', base_iri="urn:q:", prefix="q", classes=[ClassSpec(name="A", description='say "hi" \\ bye')], predicates=[])
    text = onto.to_turtle()
    assert '\\"quoted\\"\\nname' in text and '\\\\ bye' in text


def test_json_round_trips():
    onto = ontology()
    assert Ontology.model_validate_json(onto.to_json()) == onto


# ------------------------------------------------------------------ registry and CLI


def test_registry_exposes_the_ontology(run):
    pack = get("pharma")
    assert pack.ontology is not None and pack.conformance(run.tables).ok
    with pytest.raises(ValueError, match="no ontology"):
        get("social").conformance(run.tables)


def test_cli_exports_and_checks(tmp_path):
    result = runner.invoke(app, ["ontology", "pharma", "--format", "json"])
    assert result.exit_code == 0 and '"name": "graphfaker-pharma"' in result.output
    result = runner.invoke(app, ["ontology", "social"])
    assert result.exit_code != 0

    out = tmp_path / "kg"
    result = runner.invoke(app, ["generate", "pharma", "--scale", "0.01", "--seed", "3", "--out", str(out), "-q"])
    assert result.exit_code == 0, result.output
    assert (out / "ontology.ttl").read_text(encoding="utf-8").startswith("@prefix")
    result = runner.invoke(app, ["ontology", "pharma", "--check", str(out)])
    assert result.exit_code == 0 and "PASS" in result.output

    (out / "nodes" / "Gene.parquet").unlink()
    result = runner.invoke(app, ["ontology", "pharma", "--check", str(out)])
    assert result.exit_code == 1 and "FAIL" in result.output
