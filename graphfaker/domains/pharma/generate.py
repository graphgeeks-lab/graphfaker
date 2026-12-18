"""Assembly: run the stages in order and return a :class:`GraphRun`.

Order is part of what a seed reproduces: entities, structure, mechanisms,
observation, literature, pipeline, then the ground truth.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from graphfaker import __version__
from graphfaker.backends.tables import ID, GraphTables
from graphfaker.domains.pharma import biology, entities, pipeline
from graphfaker.domains.pharma.config import AREAS, PharmaConfig
from graphfaker.engine.run import DEFAULT_SHARD_SIZE, GraphRun, Manifest
from graphfaker.engine.seeding import Streams
from graphfaker.logger import logger

#: Edge tables in the order they are written.
EDGE_ORDER = (
    "PARTICIPATES_IN",
    "INTERACTS_WITH",
    "SUBCLASS_OF",
    "IN_AREA",
    "HAS_PROTEIN_CLASS",
    "IS_A",
    "ASSOCIATED_WITH",
    "TARGETS",
    "DEVELOPS",
    "TESTS",
    "STUDIES",
    "RUN_AT",
    "SPONSORED_BY",
    "TREATS",
    "MENTIONS_GENE",
    "MENTIONS_DISEASE",
)
#: Negatives drawn per hidden link, of each kind.
NEGATIVES_PER_POSITIVE = 1


def generate(
    config: PharmaConfig | None = None,
    *,
    seed: int | None = None,
    shard_size: int = DEFAULT_SHARD_SIZE,
    workers: int = 1,
    **overrides,
) -> GraphRun:
    """A pharma R&D knowledge graph with its mechanisms recorded."""
    config = PharmaConfig(**{**(config.model_dump() if config else {}), **overrides})
    root = Streams.root(seed)
    (
        node_streams,
        finish_streams,
        structure_streams,
        mechanism_streams,
        observe_streams,
        literature_streams,
        pipeline_streams,
        key_streams,
    ) = root.spawn(8)

    # 1. Entities.
    tables, latent = entities.build_nodes(config, node_streams, shard_size, workers)
    tables = entities.finish_nodes(tables, config, finish_streams.rng)
    area_params = list(latent[entities.AREA].values)

    # 2. Structure.
    rng = structure_streams.rng
    hub, study = biology.gene_weights(rng, tables["Gene"].height)
    primary, pathway_genes, gene_pathways, participates = biology.pathway_membership(
        rng, tables["Gene"], tables["Pathway"], hub
    )
    ppi = biology.interactions(rng, tables["Gene"], hub, primary, pathway_genes, config.interactions_per_gene)
    parent, subclass = biology.ontology(rng, tables["Disease"])
    bio = biology.Biology(
        hub=hub,
        study=study,
        primary=primary,
        pathway_genes=pathway_genes,
        gene_pathways=gene_pathways,
        disease_area=tables["Disease"][entities.AREA].to_numpy(),
        disease_parent=parent,
        prevalence=tables["Disease"]["prevalence"].to_numpy().astype(float) + 1e-3,
        modules=[],
    )

    # 3. The truth.
    biology.mechanisms(mechanism_streams.rng, config, bio, tables["Pathway"][entities.AREA].to_numpy())

    # 4. What the graph shows of it.
    obs = biology.observe(observe_streams.rng, config, bio)
    associated, observed = biology.association_edges(
        observe_streams.rng, config, bio, obs, tables["Gene"], tables["Disease"]
    )
    publications, mentions_gene, mentions_disease = biology.literature(
        literature_streams.rng, config, bio, observed, obs.hidden, tables["Gene"], tables["Disease"]
    )

    # 5. The drug pipeline.
    pipe = pipeline.build(pipeline_streams.rng, config, bio, tables, observed, area_params)
    tables["Compound"] = pipe.compounds
    tables["Trial"] = pipe.trials
    tables["Publication"] = publications
    concept_nodes, concept_edges = entities.concepts(tables, config)
    tables.update(concept_nodes)

    logger.info(
        "pharma: %d genes, %d diseases, %d mechanisms (%d causal), %d observed and %d hidden associations, %d trials",
        tables["Gene"].height,
        tables["Disease"].height,
        len(bio.mechanisms),
        sum(m.is_causal for m in bio.mechanisms),
        observed.height,
        obs.hidden.height,
        tables["Trial"].height,
    )

    edges = {
        "PARTICIPATES_IN": participates,
        "INTERACTS_WITH": ppi,
        "SUBCLASS_OF": subclass,
        **concept_edges,
        "ASSOCIATED_WITH": associated,
        **pipe.edges,
        "MENTIONS_GENE": mentions_gene,
        "MENTIONS_DISEASE": mentions_disease,
    }

    # 6. The ground truth.
    key_rng = key_streams.rng
    truth = {
        "mechanisms": _mechanisms_frame(bio, observed, tables),
        "genes": _members_frame(bio, observed, tables),
        "evidence": _evidence_frame(bio, observed),
        "links": pl.concat(
            [
                _association_links(key_rng, bio, observed, obs.hidden, tables),
                _repurposing_links(key_rng, bio, pipe, observed, tables),
            ]
        ),
        "area": pl.DataFrame(
            [{"group": g, "name": AREAS[g], **v} for g, v in enumerate(area_params)]
        ),
    }

    # The integer group was for the stages above; the readable
    # ``therapeutic_area`` is what stays on the nodes.
    for label in ("Pathway", "Disease", "Site"):
        tables[label] = tables[label].drop(entities.AREA)
    node_order = (
        "Gene", "ProteinClass", "Pathway", "Disease", "TherapeuticArea",
        "Compound", "Trial", "Site", "Sponsor", "Publication",
    )
    graph = GraphTables(
        nodes={k: tables[k] for k in node_order},
        edges={k: edges[k] for k in EDGE_ORDER if k in edges},
    )
    node_schema = entities.schema(config)
    manifest = Manifest(
        schema_name="pharma",
        schema_digest=node_schema.digest(),
        seed=seed,
        shard_size=shard_size,
        graphfaker_version=__version__,
        created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        node_counts={k: f.height for k, f in graph.nodes.items()},
        edge_counts={k: f.height for k, f in graph.edges.items()},
        extra={"pharma": config.model_dump(mode="json")},
    )
    return GraphRun(schema=node_schema, tables=graph, manifest=manifest, truth=truth)


# ------------------------------------------------------------------ truth


def _observed_pairs(observed: pl.DataFrame) -> set[tuple[int, int]]:
    return set(zip(observed["disease"].to_list(), observed["gene"].to_list(), strict=True))


def _observed_members(observed: pl.DataFrame) -> set[tuple[int, int]]:
    """(mechanism, gene) pairs that have an edge of their own.

    Not the same as the pair being observed: two hype mechanisms can share
    a disease and a gene, and only the first one gets the edge.
    """
    planted = observed.filter(pl.col("mechanism") >= 0)
    return set(zip(planted["mechanism"].to_list(), planted["gene"].to_list(), strict=True))


def _mechanisms_frame(bio: biology.Biology, observed: pl.DataFrame, tables) -> pl.DataFrame:
    """One row per mechanism. ``roles`` and the single boolean ``is_causal``
    are what the sinks find the frame by."""
    gene_ids = tables["Gene"][ID].to_numpy()
    disease_ids = tables["Disease"][ID].to_numpy()
    pathway_ids = tables["Pathway"][ID].to_numpy()
    seen = _observed_members(observed)
    rows = [
        {
            "mechanism_id": m.mechanism_id,
            "disease": str(disease_ids[m.disease]),
            "kind": "causal" if m.is_causal else "hype",
            "is_causal": m.is_causal,
            "pathways": [str(pathway_ids[p]) for p in m.pathways],
            "n_genes": len(m.genes),
            "n_observed": sum((i, g) in seen for g in m.genes),
            "genes": [str(gene_ids[g]) for g in m.genes],
            "roles": list(m.genes.values()),
        }
        for i, m in enumerate(bio.mechanisms)
    ]
    return pl.DataFrame(rows)


def _members_frame(bio: biology.Biology, observed: pl.DataFrame, tables) -> pl.DataFrame:
    gene_ids = tables["Gene"][ID].to_numpy()
    seen = _observed_members(observed)
    rows = [
        {
            "gene_id": str(gene_ids[g]),
            "mechanism_id": m.mechanism_id,
            "role": role,
            "is_causal": m.is_causal,
            "observed": (i, g) in seen,
        }
        for i, m in enumerate(bio.mechanisms)
        for g, role in m.genes.items()
    ]
    return pl.DataFrame(rows)


def _evidence_frame(bio: biology.Biology, observed: pl.DataFrame) -> pl.DataFrame:
    """The ``ASSOCIATED_WITH`` edges that belong to a mechanism, labelled.

    Noise associations belong to none and are absent, the way unlabelled
    transactions are absent from the fraud pack's truth: an edge not listed
    here is not causal.
    """
    planted = observed.filter(pl.col("mechanism") >= 0)
    ids = [bio.mechanisms[i].mechanism_id for i in planted["mechanism"].to_list()]
    causal = [bio.mechanisms[i].is_causal for i in planted["mechanism"].to_list()]
    return pl.DataFrame(
        {
            "evidence_id": planted["evidence_id"],
            "mechanism_id": pl.Series(ids, dtype=pl.String),
            "kind": planted["kind"],
            "is_causal": pl.Series(causal, dtype=pl.Boolean),
        }
    )


LINK_SCHEMA = {
    "relation": pl.String,
    "source": pl.String,
    "target": pl.String,
    "label": pl.Boolean,
    "kind": pl.String,
}


def _association_links(
    rng: np.random.Generator, bio: biology.Biology, observed: pl.DataFrame, hidden: pl.DataFrame, tables
) -> pl.DataFrame:
    """Gene-disease link prediction: hidden true links and two kinds of
    negative per positive.

    ``random_negative`` is any unobserved, untrue pair. ``hard_negative`` is
    a gene from the disease's own module pathways that does not drive it:
    close in the graph, wrong in the biology.
    """
    gene_ids = tables["Gene"][ID].to_numpy()
    disease_ids = tables["Disease"][ID].to_numpy()
    seen = _observed_pairs(observed)
    rows: list[tuple[int, int, bool, str]] = [
        (d, g, True, f"hidden_{r}")
        for d, g, r in zip(hidden["disease"].to_list(), hidden["gene"].to_list(), hidden["role"].to_list(), strict=True)
    ]
    used = set(bio.truth) | seen
    n_genes = len(gene_ids)
    for d, _, _, _ in list(rows):
        for _ in range(NEGATIVES_PER_POSITIVE):
            for _attempt in range(20):
                g = int(rng.integers(n_genes))
                if (d, g) not in used:
                    used.add((d, g))
                    rows.append((d, g, False, "random_negative"))
                    break
            module = np.unique(np.concatenate([bio.pathway_genes[p] for p in bio.modules[d]]))
            pool = [int(g) for g in module if (d, int(g)) not in used]
            if pool:
                g = int(rng.choice(pool))
                used.add((d, g))
                rows.append((d, g, False, "hard_negative"))
    if not rows:
        return pl.DataFrame(schema=LINK_SCHEMA)
    return pl.DataFrame(
        {
            "relation": ["ASSOCIATED_WITH"] * len(rows),
            "source": [str(gene_ids[g]) for _, g, _, _ in rows],
            "target": [str(disease_ids[d]) for d, _, _, _ in rows],
            "label": [r[2] for r in rows],
            "kind": [r[3] for r in rows],
        },
        schema=LINK_SCHEMA,
    )


def _repurposing_links(
    rng: np.random.Generator, bio: biology.Biology, pipe: pipeline.Pipeline, observed: pl.DataFrame, tables
) -> pl.DataFrame:
    """Drug repurposing: diseases a clinical compound's primary target truly
    drives, never tested. Negatives are diseases its target has nothing to
    do with; the hard ones are diseases it is *observed* against through
    noise or hype."""
    cpd_ids = tables["Compound"][ID].to_numpy()
    disease_ids = tables["Disease"][ID].to_numpy()
    by_gene: dict[int, list[int]] = {}
    for (d, g), (_, role) in bio.truth.items():
        if role == biology.DRIVER:
            by_gene.setdefault(g, []).append(d)
    spurious: dict[int, list[int]] = {}
    for d, g, kind in zip(observed["disease"].to_list(), observed["gene"].to_list(), observed["kind"].to_list(), strict=True):
        if kind in (biology.NOISE, biology.HYPED):
            spurious.setdefault(g, []).append(d)
    n_dis = len(disease_ids)
    rows: list[tuple[int, int, bool, str]] = []
    for c, t in sorted(pipe.leads.items()):
        for d in by_gene.get(t, []):
            if (c, d) in pipe.tested:
                continue
            rows.append((c, d, True, "repurposing"))
            for _attempt in range(20):
                x = int(rng.integers(n_dis))
                if (x, t) not in bio.truth and (c, x) not in pipe.tested:
                    rows.append((c, x, False, "random_negative"))
                    break
            hard = [x for x in spurious.get(t, []) if (c, x) not in pipe.tested]
            if hard:
                rows.append((c, int(rng.choice(hard)), False, "hard_negative"))
    if not rows:
        return pl.DataFrame(schema=LINK_SCHEMA)
    # One row per pair: the random and the hard negative can be the same disease.
    return pl.DataFrame(
        {
            "relation": ["TREATS"] * len(rows),
            "source": [str(cpd_ids[c]) for c, _, _, _ in rows],
            "target": [str(disease_ids[d]) for _, d, _, _ in rows],
            "label": [r[2] for r in rows],
            "kind": [r[3] for r in rows],
        },
        schema=LINK_SCHEMA,
    ).unique(subset=["source", "target"], keep="first", maintain_order=True)
