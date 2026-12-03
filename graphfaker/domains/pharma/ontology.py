"""The ontology of the pharma knowledge graph.

Every node label, relationship, attribute and allowed value the pack
produces is declared here, under a small upper level modelled on Biolink's
(``NamedThing`` > ``BiologicalEntity`` > ``Gene``...), with alignments to
Biolink and schema.org. The enumerations are the generator's own
constants, so the ontology and the data cannot drift apart, and
:func:`check` holds every generated graph to it.

**Alignments are intended, not certified.** ``exact`` is used only where the
term is the same thing (a gene is a ``biolink:Gene``); everything else is
``close``. Check them against the Biolink release you integrate with.

Three taxonomies are part of the graph itself, not only of this file: the
disease ontology (``SUBCLASS_OF``, rooted in a ``TherapeuticArea`` through
``IN_AREA``) and the protein classification (``IS_A``). In the OWL export
their terms are classes, so a generated knowledge graph comes with an
ontology that opens in Protégé or loads into Neo4j with neosemantics.
"""

from __future__ import annotations

import polars as pl

from graphfaker.backends.tables import ID, SOURCE, TARGET, GraphTables
from graphfaker.domains.pharma.biology import PPI_METHODS, SOURCES
from graphfaker.domains.pharma.config import AREAS
from graphfaker.domains.pharma.entities import (
    CHROMOSOMES,
    JOURNALS,
    MODALITIES,
    PATHWAY_SOURCES,
    PROTEIN_CLASS_TREE,
    PROTEIN_CLASSES,
    SITE_COUNTRIES,
    SPONSOR_KINDS,
)
from graphfaker.domains.pharma.pipeline import ACTIONS, TRIAL_OUTCOMES, TRIAL_STATUSES
from graphfaker.engine.run import GraphRun
from graphfaker.schema.ontology import (
    AttributeSpec,
    ClassSpec,
    Conformance,
    Mapping,
    Ontology,
    PredicateSpec,
    Violation,
)

BASE_IRI = "urn:graphfaker:pharma:"
VERSION = "0.1"


def _exact(curie: str) -> Mapping:
    return Mapping(curie=curie, relation="exact")


def _close(curie: str) -> Mapping:
    return Mapping(curie=curie, relation="close")


def _a(name, datatype, description="", **kw) -> AttributeSpec:
    return AttributeSpec(name=name, datatype=datatype, description=description, **kw)


AREA_ATTR = _a("therapeutic_area", "string", "The therapeutic area, as a label.", enum=AREAS)


def ontology() -> Ontology:
    """The pharma ontology, built fresh from the pack's constants."""
    actions = sorted({a for values in ACTIONS.values() for a in values})
    classes = [
        # ---- upper level
        ClassSpec(name="NamedThing", abstract=True, description="Anything in the graph.", mappings=[_exact("biolink:NamedThing")]),
        ClassSpec(name="BiologicalEntity", parent="NamedThing", abstract=True, mappings=[_exact("biolink:BiologicalEntity")]),
        ClassSpec(name="DiseaseOrPhenotype", parent="BiologicalEntity", abstract=True, mappings=[_exact("biolink:DiseaseOrPhenotypicFeature")]),
        ClassSpec(name="ChemicalEntity", parent="NamedThing", abstract=True, mappings=[_exact("biolink:ChemicalEntity")]),
        ClassSpec(name="Study", parent="NamedThing", abstract=True, mappings=[_close("biolink:Study"), _close("schema:MedicalStudy")]),
        ClassSpec(name="Organization", parent="NamedThing", abstract=True, mappings=[_close("biolink:Agent"), _exact("schema:Organization")]),
        ClassSpec(name="InformationContentEntity", parent="NamedThing", abstract=True, mappings=[_exact("biolink:InformationContentEntity")]),
        ClassSpec(name="Concept", parent="NamedThing", abstract=True, description="A term in a classification.", mappings=[_close("biolink:OntologyClass"), _close("skos:Concept")]),
        # ---- what the graph contains
        ClassSpec(
            name="Gene",
            parent="BiologicalEntity",
            description="A gene and, for targets, the protein it encodes.",
            mappings=[_exact("biolink:Gene")],
            identifier_space="HGNC",
            id_prefix="gene",
            attributes=[
                _a("symbol", "string", "A generated HGNC-style symbol; it names no real gene."),
                _a("protein_class", "string", "The most specific protein class, as a label.", enum=PROTEIN_CLASSES),
                _a("chromosome", "string", enum=CHROMOSOMES),
                _a("length_kb", "float", "Genomic length.", minimum=0.0, unit="kb"),
            ],
        ),
        ClassSpec(
            name="Pathway",
            parent="BiologicalEntity",
            mappings=[_exact("biolink:Pathway")],
            identifier_space="Reactome",
            id_prefix="pw",
            attributes=[_a("name", "string"), _a("source", "string", "The pathway database it is modelled on.", enum=PATHWAY_SOURCES), AREA_ATTR],
        ),
        ClassSpec(
            name="Disease",
            parent="DiseaseOrPhenotype",
            concept=True,
            mappings=[_exact("biolink:Disease")],
            identifier_space="MONDO",
            id_prefix="dis",
            attributes=[
                _a("name", "string", "A generated label; it names no real disease."),
                _a("prevalence", "float", "Cases per 100,000.", minimum=0.0, unit="per 100,000"),
                AREA_ATTR,
            ],
        ),
        ClassSpec(
            name="Compound",
            parent="ChemicalEntity",
            description="A drug candidate of any modality.",
            mappings=[_close("biolink:MolecularEntity")],
            identifier_space="ChEMBL",
            id_prefix="cpd",
            attributes=[
                _a("name", "string", "A generated development code."),
                _a("modality", "string", enum=MODALITIES),
                _a("molecular_weight", "float", minimum=150.0, maximum=900.0, unit="Da"),
                _a("logp", "float", "Octanol-water partition coefficient.", minimum=-2.0, maximum=8.0),
                _a("max_phase", "integer", "Highest clinical phase reached; 4 is approved.", minimum=0, maximum=4),
            ],
        ),
        ClassSpec(
            name="Trial",
            parent="Study",
            description="A clinical trial of one compound in one disease.",
            mappings=[_close("schema:MedicalTrial")],
            identifier_space="ClinicalTrials.gov (NCT)",
            id_prefix="trial",
            attributes=[
                _a("phase", "integer", minimum=1, maximum=3),
                _a("start_year", "integer", minimum=1900, maximum=2200),
                _a("status", "string", enum=TRIAL_STATUSES),
                _a("outcome", "string", "Absent while recruiting.", required=False, enum=TRIAL_OUTCOMES),
                _a("enrollment", "integer", minimum=0, unit="patients"),
            ],
        ),
        ClassSpec(
            name="Site",
            parent="Organization",
            description="A hospital or unit that runs trials.",
            mappings=[_close("schema:MedicalOrganization")],
            identifier_space="ROR",
            id_prefix="site",
            attributes=[
                _a("name", "string"),
                _a("country", "string", "ISO 3166-1 alpha-2.", enum=SITE_COUNTRIES),
                _a("enrollment_rate", "float", minimum=0.0, unit="patients per trial-month"),
                AREA_ATTR,
            ],
        ),
        ClassSpec(
            name="Sponsor",
            parent="Organization",
            mappings=[_close("schema:Organization")],
            identifier_space="ROR",
            id_prefix="spn",
            attributes=[_a("name", "string"), _a("kind", "string", enum=SPONSOR_KINDS)],
        ),
        ClassSpec(
            name="Publication",
            parent="InformationContentEntity",
            mappings=[_exact("biolink:Publication"), _close("schema:ScholarlyArticle")],
            identifier_space="PubMed",
            id_prefix="pub",
            attributes=[
                _a("year", "integer", minimum=1900, maximum=2200),
                _a("journal", "string", enum=JOURNALS),
                _a("citations", "integer", minimum=0),
            ],
        ),
        ClassSpec(
            name="TherapeuticArea",
            parent="Concept",
            concept=True,
            description="The top of the disease classification.",
            identifier_space="EFO therapeutic area",
            id_prefix="ta",
            attributes=[_a("name", "string", enum=AREAS)],
        ),
        ClassSpec(
            name="ProteinClass",
            parent="Concept",
            concept=True,
            description="A class in the protein classification, after ChEMBL's.",
            identifier_space="ChEMBL protein classification",
            id_prefix="pc",
            attributes=[_a("name", "string", enum=list(PROTEIN_CLASS_TREE)), _a("level", "integer", "1 at the top.", minimum=1, maximum=2)],
        ),
    ]
    predicates = [
        PredicateSpec(
            name="PARTICIPATES_IN", domain="Gene", range="Pathway", source_min=1,
            description="The gene's product takes part in the pathway.",
            mappings=[_close("biolink:participates_in")],
            attributes=[_a("is_primary", "boolean", "The pathway the gene mainly belongs to.")],
        ),
        PredicateSpec(
            name="INTERACTS_WITH", domain="Gene", range="Gene", symmetric=True,
            description="The two gene products physically interact. Stored once per pair.",
            mappings=[_close("biolink:physically_interacts_with")],
            attributes=[_a("confidence", "float", minimum=0.0, maximum=1.0), _a("method", "string", enum=PPI_METHODS)],
        ),
        PredicateSpec(
            name="SUBCLASS_OF", domain="Disease", range="Disease", cardinality="many_to_one",
            transitive=True, acyclic=True, semantics="subclass_of",
            description="A disease is a subtype of another.",
            mappings=[_exact("biolink:subclass_of"), _exact("rdfs:subClassOf")],
        ),
        PredicateSpec(
            name="IN_AREA", domain="Disease", range="TherapeuticArea", cardinality="many_to_one",
            source_min=1, semantics="subclass_of",
            description="The therapeutic area a disease is classified under.",
        ),
        PredicateSpec(
            name="HAS_PROTEIN_CLASS", domain="Gene", range="ProteinClass", cardinality="many_to_one",
            source_min=1, description="The most specific class of the gene's product.",
        ),
        PredicateSpec(
            name="IS_A", domain="ProteinClass", range="ProteinClass", cardinality="many_to_one",
            transitive=True, acyclic=True, semantics="subclass_of",
            description="A protein class specialises another.",
            mappings=[_exact("biolink:subclass_of"), _exact("rdfs:subClassOf")],
        ),
        PredicateSpec(
            name="ASSOCIATED_WITH", domain="Gene", range="Disease",
            description="A curated gene-disease association. Observed, not necessarily causal.",
            mappings=[_close("biolink:gene_associated_with_condition")],
            attributes=[
                _a("evidence_id", "string"),
                _a("score", "float", "Curated association score.", minimum=0.0, maximum=1.0),
                _a("source_type", "string", "Kind of evidence.", enum=SOURCES),
                _a("evidence_count", "integer", "Papers co-mentioning the pair.", minimum=1),
                _a("first_reported", "integer", minimum=1900, maximum=2200),
            ],
        ),
        PredicateSpec(
            name="TARGETS", domain="Compound", range="Gene", source_min=1,
            description="The compound binds the gene's product.",
            mappings=[_close("biolink:directly_physically_interacts_with")],
            attributes=[
                _a("pchembl", "float", "-log10 of the activity in molar.", minimum=0.0, maximum=14.0),
                _a("action", "string", enum=actions),
                _a("is_primary", "boolean", "The series' intended target."),
            ],
        ),
        PredicateSpec(
            name="DEVELOPS", domain="Sponsor", range="Compound", cardinality="one_to_many", target_min=1,
            description="The sponsor owns the compound's series.",
        ),
        PredicateSpec(name="TESTS", domain="Trial", range="Compound", cardinality="many_to_one", source_min=1),
        PredicateSpec(name="STUDIES", domain="Trial", range="Disease", cardinality="many_to_one", source_min=1),
        PredicateSpec(name="RUN_AT", domain="Trial", range="Site", source_min=1),
        PredicateSpec(
            name="SPONSORED_BY", domain="Trial", range="Sponsor", cardinality="many_to_one", source_min=1,
            mappings=[_close("schema:sponsor")],
        ),
        PredicateSpec(
            name="TREATS", domain="Compound", range="Disease",
            description="An approved indication.",
            mappings=[_close("biolink:treats")],
            attributes=[_a("approved", "integer", "Year of approval.", minimum=1900, maximum=2200)],
        ),
        PredicateSpec(name="MENTIONS_GENE", domain="Publication", range="Gene", mappings=[_close("biolink:mentions")]),
        PredicateSpec(name="MENTIONS_DISEASE", domain="Publication", range="Disease", mappings=[_close("biolink:mentions")]),
    ]
    return Ontology(
        name="graphfaker-pharma",
        version=VERSION,
        description=(
            "Classes, relationships and attributes of GraphFaker's synthetic pharma R&D knowledge "
            "graph. Every instance is generated; no identifier or label refers to a real gene, "
            "disease, compound or trial."
        ),
        base_iri=BASE_IRI,
        prefix="gfp",
        classes=classes,
        predicates=predicates,
    )


# ------------------------------------------------------------------ domain rules


def _pairs(frame: pl.DataFrame) -> dict[str, str]:
    return dict(zip(frame[SOURCE].to_list(), frame[TARGET].to_list(), strict=True))


def _rule(violations: list[Violation], name: str, subject: str, message: str, bad: list) -> None:
    if bad:
        violations.append(Violation(rule=name, subject=subject, message=message, count=len(bad), examples=[str(b) for b in bad[:3]]))


def check(run: GraphRun | GraphTables) -> Conformance:
    """The ontology's shape check plus the rules that make the graph
    consistent with itself, which no domain-and-range declaration states."""
    tables = run.tables if isinstance(run, GraphRun) else run
    onto = ontology()
    result = onto.check(tables)
    n, e = tables.nodes, tables.edges
    violations = list(result.violations)
    rules = 0
    try:
        area_of = dict(zip(n["Disease"][ID].to_list(), n["Disease"]["therapeutic_area"].to_list(), strict=True))
        area_name = dict(zip(n["TherapeuticArea"][ID].to_list(), n["TherapeuticArea"]["name"].to_list(), strict=True))

        rules += 1
        _rule(violations, "rule", "SUBCLASS_OF", "a subtype in a different area from its parent",
              [c for c, p in _pairs(e["SUBCLASS_OF"]).items() if area_of.get(c) != area_of.get(p)])
        rules += 1
        _rule(violations, "rule", "IN_AREA", "the edge disagrees with therapeutic_area",
              [d for d, a in _pairs(e["IN_AREA"]).items() if area_name.get(a) != area_of.get(d)])

        pclass = dict(zip(n["Gene"][ID].to_list(), n["Gene"]["protein_class"].to_list(), strict=True))
        pc_name = dict(zip(n["ProteinClass"][ID].to_list(), n["ProteinClass"]["name"].to_list(), strict=True))
        rules += 1
        _rule(violations, "rule", "HAS_PROTEIN_CLASS", "the edge disagrees with protein_class",
              [g for g, c in _pairs(e["HAS_PROTEIN_CLASS"]).items() if pc_name.get(c) != pclass.get(g)])
        rules += 1
        _rule(violations, "rule", "IS_A", "disagrees with the protein classification",
              [c for c, p in _pairs(e["IS_A"]).items() if PROTEIN_CLASS_TREE.get(pc_name.get(c)) != pc_name.get(p)])

        phase = dict(zip(n["Compound"][ID].to_list(), n["Compound"]["max_phase"].to_list(), strict=True))
        rules += 1
        _rule(violations, "rule", "TREATS", "an approved indication for a compound not at phase 4",
              [c for c in e["TREATS"][SOURCE].to_list() if phase.get(c) != 4])

        primaries = e["TARGETS"].filter(pl.col("is_primary")).group_by(SOURCE).len()
        rules += 1
        _rule(violations, "rule", "TARGETS", "compounds without exactly one primary target",
              primaries.filter(pl.col("len") != 1)[SOURCE].to_list() + sorted(set(phase) - set(primaries[SOURCE].to_list())))

        developer = _pairs(e["DEVELOPS"].select([pl.col(TARGET).alias(SOURCE), pl.col(SOURCE).alias(TARGET)]))
        tested = _pairs(e["TESTS"])
        rules += 1
        _rule(violations, "rule", "SPONSORED_BY", "a trial sponsored by someone other than its compound's developer",
              [t for t, s in _pairs(e["SPONSORED_BY"]).items() if developer.get(tested.get(t)) != s])

        trials = n["Trial"]
        rules += 1
        _rule(violations, "rule", "Trial", "an outcome on a recruiting trial, or none on a finished one",
              trials.filter((pl.col("status") == "recruiting") != pl.col("outcome").is_null())[ID].to_list())
    except KeyError as missing:
        # The shape check has already reported what is absent.
        violations.append(Violation(rule="rule", subject=str(missing), message="rules skipped: table or column absent", count=1))
    return Conformance(ontology=result.ontology, checks=result.checks + rules, violations=violations)
