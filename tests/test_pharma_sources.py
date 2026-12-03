"""The multi-source pharma graph: planted mess, an honest answer key, a fair evaluator."""

from __future__ import annotations

import polars as pl
import pytest

from graphfaker.domains.pharma import (
    evaluate_resolution,
    generate,
    generate_sources,
    resolution_baseline,
)
from graphfaker.domains.pharma.resolution import normalize
from graphfaker.domains.pharma.sources import ASSERTED_BY, RESOLVABLE


@pytest.fixture(scope="module")
def medium():
    return generate_sources(scale=0.02, seed=7, mess="medium")


@pytest.fixture(scope="module")
def high():
    return generate_sources(scale=0.02, seed=7, mess="high")


def _oracle(run):
    cw = run.truth["crosswalk"]
    return cw.group_by("record_id").agg(pl.col("entity").first().alias("cluster"))


def test_same_seed_same_sources(medium):
    again = generate_sources(scale=0.02, seed=7, mess="medium")
    assert again.truth["crosswalk"].equals(medium.truth["crosswalk"])
    for label in RESOLVABLE:
        assert again.tables.nodes[label].equals(medium.tables.nodes[label])


def test_the_clean_graph_underneath_is_the_pharma_pack(medium):
    clean = generate(scale=0.02, seed=7)
    entities = medium.truth["entities"]
    for label in RESOLVABLE:
        assert entities.filter(pl.col("label") == label).height == clean.tables.nodes[label].height
    assert medium.truth["links"].equals(clean.truth["links"])


def test_every_record_is_in_the_crosswalk_and_nothing_leaks(medium):
    cw = medium.truth["crosswalk"]
    known = set(medium.truth["entities"]["entity"].to_list())
    for label in RESOLVABLE:
        nodes = medium.tables.nodes[label]
        assert set(nodes["id"].to_list()) == set(cw.filter(pl.col("label") == label)["record_id"].to_list())
        assert "entity" not in nodes.columns  # the answer is not on the records
    assert set(cw["entity"].to_list()) <= known


def test_several_records_per_entity_and_every_kind_of_mess(medium):
    cw = medium.truth["crosswalk"]
    for label in ("Gene", "Disease", "Compound"):
        part = cw.filter(pl.col("label") == label)
        assert part["record_id"].n_unique() > part["entity"].n_unique()
    forms = set(cw["form"].to_list())
    assert {"current", "previous", "alias", "synonym", "variant", "code", "inn"} <= forms
    sources = set(medium.tables.nodes["Gene"][ASSERTED_BY].to_list())
    assert sources == {"gene_registry", "genome_db", "literature_miner", "chem_db"}


def test_conflicts_are_what_the_records_say(medium):
    conflicts = medium.truth["conflicts"]
    assert conflicts.height > 0
    rows = {}
    for label in RESOLVABLE:
        for r in medium.tables.nodes[label].iter_rows(named=True):
            rows[r["id"]] = r
    for c in conflicts.iter_rows(named=True):
        assert str(rows[c["record"]][c["attribute"]]) == c["written"] != c["true"]


def test_a_perfect_resolution_scores_perfectly(medium):
    res = evaluate_resolution(medium, _oracle(medium))
    m = res["matching"]
    assert m["f1"].to_list() == [1.0] * len(RESOLVABLE)
    assert m["false_merges"].sum() == 0
    # ambiguous records (one string, two genes) cost even a perfect resolver a little
    assert res["paths"]["recall"] >= 0.97


def test_loading_sources_side_by_side_answers_no_cross_source_question(medium):
    none = evaluate_resolution(medium, resolution_baseline(medium, "none"))
    assert none["paths"]["recovered"] == 0
    assert none["matching"]["recall"].to_list() == [0.0] * len(RESOLVABLE)


def test_better_baselines_recover_more_and_dictionaries_merge_wrongly(high):
    scores = {m: evaluate_resolution(high, resolution_baseline(high, m)) for m in ("exact", "dictionary")}
    assert scores["dictionary"]["paths"]["recall"] > scores["exact"]["paths"]["recall"]
    gene = {m: s["matching"].filter(pl.col("label") == "Gene").row(0, named=True) for m, s in scores.items()}
    assert gene["dictionary"]["recall"] > gene["exact"]["recall"]
    assert gene["dictionary"]["false_merges"] > 0  # colliding aliases


def test_more_mess_more_records(medium):
    low = generate_sources(scale=0.02, seed=7, mess="low")
    for label in ("Gene", "Disease", "Site"):
        assert medium.tables.nodes[label].height > low.tables.nodes[label].height


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("GFX-001774", "GFX001774"),
        ("GFX-001774", "gfx-1774"),
        ("Collins LLC", "COLLINS"),
        ("Fowler, Holmes and Bird", "Fowler, Holmes & Bird"),
        ("sarcoidosis, allergic", "allergic sarcoidosis"),
        ("West Amystad Univ. Hosp.", "West Amystad University Hospital"),
    ],
)
def test_normalize_meets_the_variants_it_is_meant_to(a, b):
    assert normalize(a) == normalize(b)
