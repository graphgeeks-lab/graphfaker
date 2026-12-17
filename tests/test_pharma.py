"""The pharma knowledge graph: structure, the truth, and what leaks.

The tests that matter most are the ones that would catch the truth leaking
into the graph. A hidden link that is secretly an edge, or a node column
that says which gene drives what, would make every link-prediction score
on this dataset meaningless.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from graphfaker.backends.tables import ID, SOURCE, TARGET
from graphfaker.domains import get
from graphfaker.domains.pharma import PharmaConfig, baseline_report, evaluate, evidence_report, generate
from graphfaker.engine.run import fingerprint
from graphfaker.sinks.truth import layout


@pytest.fixture(scope="module")
def run():
    return generate(scale=0.02, hardness="medium", seed=11)


@pytest.fixture(scope="module")
def runs():
    return {h: generate(scale=0.05, hardness=h, seed=5) for h in ("low", "high")}


# ------------------------------------------------------------------ shape


def test_same_seed_same_graph():
    a = generate(scale=0.01, seed=3)
    b = generate(scale=0.01, seed=3)
    c = generate(scale=0.01, seed=4)
    assert fingerprint(a) == fingerprint(b)
    assert fingerprint(a) != fingerprint(c)


def test_every_entity_and_relationship_is_there(run):
    assert set(run.tables.nodes) == {
        "Gene", "Pathway", "Disease", "Compound", "Trial", "Site", "Sponsor", "Publication",
        "TherapeuticArea", "ProteinClass",
    }
    for name, frame in run.tables.edges.items():
        assert frame.height > 0, name
    config = PharmaConfig(scale=0.02)
    assert run.tables.nodes["Gene"].height == config.num_genes
    assert run.tables.nodes["Gene"]["symbol"].n_unique() == config.num_genes


def test_edges_join_one_endpoint_type_each(run):
    ids = {label: set(frame[ID].to_list()) for label, frame in run.tables.nodes.items()}
    expected = {
        "PARTICIPATES_IN": ("Gene", "Pathway"),
        "INTERACTS_WITH": ("Gene", "Gene"),
        "SUBCLASS_OF": ("Disease", "Disease"),
        "IN_AREA": ("Disease", "TherapeuticArea"),
        "HAS_PROTEIN_CLASS": ("Gene", "ProteinClass"),
        "IS_A": ("ProteinClass", "ProteinClass"),
        "ASSOCIATED_WITH": ("Gene", "Disease"),
        "TARGETS": ("Compound", "Gene"),
        "DEVELOPS": ("Sponsor", "Compound"),
        "TESTS": ("Trial", "Compound"),
        "STUDIES": ("Trial", "Disease"),
        "RUN_AT": ("Trial", "Site"),
        "SPONSORED_BY": ("Trial", "Sponsor"),
        "TREATS": ("Compound", "Disease"),
        "MENTIONS_GENE": ("Publication", "Gene"),
        "MENTIONS_DISEASE": ("Publication", "Disease"),
    }
    assert set(run.tables.edges) == set(expected)
    for name, (src, dst) in expected.items():
        frame = run.tables.edges[name]
        assert set(frame[SOURCE].to_list()) <= ids[src], name
        assert set(frame[TARGET].to_list()) <= ids[dst], name
        assert frame.select([SOURCE, TARGET]).is_duplicated().sum() == 0, f"{name} has duplicate pairs"


def test_interactions_and_ontology_are_well_formed(run):
    ppi = run.tables.edges["INTERACTS_WITH"]
    assert ppi.filter(pl.col(SOURCE) == pl.col(TARGET)).height == 0
    # The ontology is a forest: every disease has at most one parent, and
    # following parents always ends at a root.
    sub = run.tables.edges["SUBCLASS_OF"]
    assert sub[SOURCE].n_unique() == sub.height
    parent = dict(zip(sub[SOURCE].to_list(), sub[TARGET].to_list(), strict=True))
    area = dict(zip(run.tables.nodes["Disease"][ID].to_list(), run.tables.nodes["Disease"]["therapeutic_area"].to_list(), strict=True))
    for child, up in parent.items():
        assert area[child] == area[up], "a subtype is in its parent's area"
        seen = {child}
        while up in parent:
            assert up not in seen, "cycle in the disease ontology"
            seen.add(up)
            up = parent[up]


def test_degree_is_heavy_tailed(run):
    """A few genes are hubs, most are not: the property a uniform fake-data
    generator does not have and a knowledge graph always does."""
    ppi = run.tables.edges["INTERACTS_WITH"]
    degree = pl.concat([ppi[SOURCE], ppi[TARGET]]).value_counts()["count"].to_numpy()
    assert degree.max() >= 4 * np.median(degree)
    papers = run.tables.edges["MENTIONS_GENE"][TARGET].value_counts()["count"].to_numpy()
    assert papers.max() >= 10 * np.median(papers)


# ------------------------------------------------------------------ leakage


def test_no_node_or_edge_column_names_the_truth(run):
    for label, frame in run.tables.nodes.items():
        for column in frame.columns:
            assert not any(word in column for word in ("causal", "driver", "mechanism", "hype", "truth")), (label, column)
    assoc = run.tables.edges["ASSOCIATED_WITH"]
    assert set(assoc.columns) == {SOURCE, TARGET, "evidence_id", "score", "source_type", "evidence_count", "first_reported"}
    assert assoc["evidence_id"].n_unique() == assoc.height


def test_hidden_links_are_not_edges_and_negatives_are_not_true(run):
    links = run.truth["links"].filter(pl.col("relation") == "ASSOCIATED_WITH")
    edges = set(zip(run.tables.edges["ASSOCIATED_WITH"][SOURCE].to_list(), run.tables.edges["ASSOCIATED_WITH"][TARGET].to_list(), strict=True))
    pairs = list(zip(links[SOURCE].to_list(), links[TARGET].to_list(), strict=True))
    assert not edges & set(pairs), "a link the predictor is asked for is already an edge"
    assert len(set(pairs)) == len(pairs)

    mech = run.truth["mechanisms"].filter(pl.col("is_causal")).explode(["genes", "roles"])
    true_pairs = set(zip(mech["genes"].to_list(), mech["disease"].to_list(), strict=True))
    for (g, d), label in zip(pairs, links["label"].to_list(), strict=True):
        assert ((g, d) in true_pairs) == label

    repurposing = run.truth["links"].filter(pl.col("relation") == "TREATS")
    treats = set(zip(run.tables.edges["TREATS"][SOURCE].to_list(), run.tables.edges["TREATS"][TARGET].to_list(), strict=True))
    assert not treats & set(zip(repurposing[SOURCE].to_list(), repurposing[TARGET].to_list(), strict=True))


def test_truth_tables_agree_with_the_edges(run):
    assoc = run.tables.edges["ASSOCIATED_WITH"]
    evidence = run.truth["evidence"]
    assert set(evidence["evidence_id"].to_list()) <= set(assoc["evidence_id"].to_list())

    labelled = assoc.join(evidence, on="evidence_id").join(
        run.truth["genes"].select(["gene_id", "mechanism_id", "observed"]),
        left_on=[SOURCE, "mechanism_id"],
        right_on=["gene_id", "mechanism_id"],
    )
    assert labelled.height == evidence.height, "every labelled edge is its mechanism's gene"
    assert labelled["observed"].all()

    members = run.truth["genes"]
    assert members.filter(pl.col("observed")).height == evidence.height


def test_the_sinks_find_the_truth_by_shape(run):
    found = layout(run.truth, run.tables)
    assert found.patterns[0] == "mechanisms" and found.pattern_id == "mechanism_id"
    assert found.members[0] == "genes" and found.member_label == "Gene"
    assert found.events[0] == "evidence" and found.event_id == "evidence_id"
    assert found.label == "is_causal"
    assert set(found.latent) == {"Area"}


# ------------------------------------------------------------------ the pipeline


def test_approved_compounds_finished_phase_three(run):
    compounds = run.tables.nodes["Compound"]
    approved = set(run.tables.edges["TREATS"][SOURCE].to_list())
    phase = dict(zip(compounds[ID].to_list(), compounds["max_phase"].to_list(), strict=True))
    assert all(phase[c] == 4 for c in approved)
    trials = run.tables.nodes["Trial"]
    assert set(trials["phase"].unique().to_list()) <= {1, 2, 3}
    ongoing = trials.filter(pl.col("status") == "recruiting")
    assert ongoing["outcome"].null_count() == ongoing.height


def test_trials_on_causal_targets_succeed_more_often():
    """The finding the pipeline encodes: phase 2 succeeds more often when
    the target truly drives the disease."""
    run = generate(scale=0.2, hardness="high", seed=2)
    e = run.tables.edges
    trials = run.tables.nodes["Trial"].filter(pl.col("phase") == 2, pl.col("outcome").is_not_null())
    primary = e["TARGETS"].filter(pl.col("is_primary")).select([pl.col(SOURCE).alias("compound"), pl.col(TARGET).alias("gene")])
    frame = (
        trials.join(e["TESTS"].rename({SOURCE: ID, TARGET: "compound"}), on=ID)
        .join(e["STUDIES"].rename({SOURCE: ID, TARGET: "disease"}), on=ID)
        .join(primary, on="compound")
    )
    mech = run.truth["mechanisms"].filter(pl.col("is_causal")).explode(["genes", "roles"])
    causal = mech.select([pl.col("genes").alias("gene"), "disease"]).with_columns(pl.lit(True).alias("causal"))
    frame = frame.join(causal, on=["gene", "disease"], how="left").with_columns(pl.col("causal").fill_null(False))
    rate = frame.group_by("causal").agg((pl.col("outcome") == "met_primary_endpoint").mean().alias("success"))
    rates = dict(zip(rate["causal"].to_list(), rate["success"].to_list(), strict=True))
    assert rates[True] > rates[False] + 0.15, rates


# ------------------------------------------------------------------ scoring


def test_an_oracle_scores_perfectly(run):
    links = run.truth["links"]
    for relation in ("ASSOCIATED_WITH", "TREATS"):
        rows = links.filter(pl.col("relation") == relation)
        scores = rows.select([SOURCE, TARGET, pl.col("label").cast(pl.Float64).alias("score")])
        result = evaluate(run, scores, relation)
        assert result.auc == 1.0 and result.average_precision == 1.0, relation


def test_a_predictor_that_ties_gets_no_credit_for_row_order(run):
    links = run.truth["links"].filter(pl.col("relation") == "ASSOCIATED_WITH")
    flat = links.select([SOURCE, TARGET, pl.lit(1.0).alias("score")])
    result = evaluate(run, flat)
    assert result.auc == 0.5
    assert result.average_precision == pytest.approx(result.n_positive / (result.n_positive + result.n_negative))


def test_hardness_hides_the_easy_signals(runs):
    """At ``low`` popularity and the curated score are good guides; at
    ``high`` they are much worse, and the structure still beats chance."""
    base = {h: dict(zip(*baseline_report(r).select(["heuristic", "auc"]).to_dict(as_series=False).values(), strict=True)) for h, r in runs.items()}
    ev = {h: dict(zip(*evidence_report(r).to_dict(as_series=False).values(), strict=True)) for h, r in runs.items()}
    assert base["low"]["gene_popularity"] > base["high"]["gene_popularity"] + 0.04
    assert base["low"]["co_mentions"] > base["high"]["co_mentions"] + 0.1
    assert ev["low"]["score"] > 0.85 and ev["high"]["score"] < 0.65
    assert base["high"]["shared_pathways"] > 0.55


def test_registered_and_runs_from_the_registry():
    domain = get("pharma")
    run = domain.run(seed=1, scale=0.01, hardness="low")
    assert run.manifest.extra["pharma"]["hardness"] == "low"
    with pytest.raises(ValueError):
        domain.run(scale=0.01, last_year=1990)


# ------------------------------------------------------------------ giveaways and dates


def _co_mentions(run, rows):
    """The pairs read straight off the mention tables by row number, as someone looking for an
    ordering would."""
    genes, diseases = run.tables.edges["MENTIONS_GENE"], run.tables.edges["MENTIONS_DISEASE"]
    n = min(genes.height, diseases.height)
    same = genes[SOURCE][:n] == diseases[SOURCE][:n]
    frame = pl.DataFrame({SOURCE: genes[TARGET][:n], TARGET: diseases[TARGET][:n], "same": same})
    return frame[rows].filter("same").select([SOURCE, TARGET])


def test_the_order_of_mentions_does_not_give_hidden_links_away(run):
    """Papers behind hidden links used to sit in one block of both tables, right after as many rows
    as the observed links' ``evidence_count`` adds up to, so a quarter of the answers could be read
    off without looking at anything else."""
    start = int(run.tables.edges["ASSOCIATED_WITH"]["evidence_count"].sum())
    hidden = run.truth["links"].filter((pl.col("relation") == "ASSOCIATED_WITH") & pl.col("label"))
    found = _co_mentions(run, slice(start, start + 200)).join(hidden, on=[SOURCE, TARGET], how="semi")
    assert found.height < 10
    for name in ("MENTIONS_GENE", "MENTIONS_DISEASE"):
        number = run.tables.edges[name][SOURCE].str.slice(4).cast(pl.Int64)
        assert number.is_sorted(), name


@pytest.mark.parametrize("years", [{}, {"first_year": 2010, "last_year": 2020}, {"first_year": 2022, "last_year": 2024}])
def test_nothing_happens_after_the_graph_was_assembled(years):
    run = generate(scale=0.1, seed=1, clinical_rate=1.0, **years)
    last = run.manifest.extra["pharma"]["last_year"]
    trials = run.tables.nodes["Trial"]
    assert trials.height > 0
    assert trials["start_year"].max() <= last
    assert run.tables.nodes["Publication"]["year"].max() <= last
    assert all(year <= last for year in run.tables.edges["TREATS"]["approved"].to_list())


def test_each_candidate_link_is_asked_once():
    links = generate(scale=0.1, seed=1, clinical_rate=1.0).truth["links"]
    assert not links.select(["relation", SOURCE, TARGET]).is_duplicated().any()


# ------------------------------------------------------------------ growing the evidence


def test_growing_the_evidence_leaves_the_biology_alone(monkeypatch):
    """Above 1.0, ``grow="evidence"`` adds papers, compounds and trials to the same genes,
    diseases and truth."""
    from graphfaker.domains.pharma import config as sizes

    for name in ("GENES", "PATHWAYS", "DISEASES", "COMPOUNDS", "SITES", "SPONSORS"):  # a small "full size"
        monkeypatch.setattr(sizes, f"BASE_{name}", getattr(sizes, f"BASE_{name}") // 50)
    one = generate(scale=1.0, seed=4)
    grown = generate(scale=4.0, seed=4, grow="evidence")
    for label in ("Gene", "Pathway", "Disease"):
        assert grown.tables.nodes[label].equals(one.tables.nodes[label]), label
    assert grown.truth["mechanisms"].equals(one.truth["mechanisms"])
    for label in ("Compound", "Publication", "Trial", "Site", "Sponsor"):
        assert 3.0 < grown.tables.nodes[label].height / one.tables.nodes[label].height < 5.0, label
    hidden = [r.truth["links"].filter(pl.col("kind").str.starts_with("hidden")) for r in (one, grown)]
    assert hidden[0].equals(hidden[1])


def test_growing_the_evidence_changes_nothing_up_to_full_size(run):
    assert fingerprint(generate(scale=0.02, hardness="medium", seed=11, grow="evidence")) == fingerprint(run)
