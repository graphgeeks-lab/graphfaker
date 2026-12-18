"""Score an entity resolution of the multi-source pharma graph, and what it recovers.

A resolution is a table ``record_id -> cluster``: records in one cluster are claimed to be
the same entity. :func:`evaluate_resolution` scores it two ways:

* **as matching**, per label: pairwise precision, recall and F1 against the crosswalk,
  entities split over several clusters, and clusters that merge different entities.
  Records the data itself makes ambiguous (one string, two genes) are left out of the pair
  counts and reported on their own.
* **as the graph a user then queries**: the share of the clean graph's
  compound -> target -> disease paths (``TARGETS`` then ``ASSOCIATED_WITH``) that the
  resolved graph contains, and how many paths it claims that the clean graph does not
  have. The two edges come from different sources (``chem_db`` and ``literature_miner``),
  so this is the question a demo on clean data answers and a production graph does not.

:func:`resolution_report` runs four baselines that use only what the sources show:

* ``none``: every record alone, i.e. the sources loaded side by side;
* ``exact``: same label and identical name;
* ``normalized``: same label and name after case, punctuation, word order, corporate
  suffixes, common abbreviations and code-name formats are normalised;
* ``dictionary``: ``normalized``, plus the registry's previous and alias symbols and the
  disease ontology's synonyms as a lookup. Aliases that collide make it merge genes
  that are not the same, which is the point.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import polars as pl

from graphfaker.backends.tables import ID, SOURCE, TARGET
from graphfaker.domains.pharma.sources import ASSERTED_BY, NAME_FIELD, RESOLVABLE
from graphfaker.engine.run import GraphRun

_SUFFIX = re.compile(r"\b(inc|llc|ltd|plc|group|corp|pharmaceuticals|therapeutics|disorder|disease)\b")
_ABBREV = {"univ": "university", "hosp": "hospital", "med": "medical", "ctr": "center",
           "gen": "general", "st": "saint", "res": "research", "inst": "institute"}  # fmt: skip


def normalize(name: str | None) -> str:
    """Lower case, no punctuation, sorted words, no corporate suffix, abbreviations expanded,
    and a code name's zero padding removed (GFX-001774 = GFX001774 = GFX-1774)."""
    if not name:
        return ""
    s = name.lower().replace("&", " and ")
    code = re.fullmatch(r"([a-z]+)[-\s]?0*(\d+)", s.strip())
    if code:
        return f"{code.group(1)}{int(code.group(2))}"
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = _SUFFIX.sub(" ", s)
    words = [_ABBREV.get(w, w) for w in s.split() if w != "and"]
    return " ".join(sorted(words))


def _pair_counts(groups: Counter) -> int:
    return sum(n * (n - 1) // 2 for n in groups.values())


def evaluate_resolution(run: GraphRun, clusters: pl.DataFrame) -> dict:
    """Score ``clusters`` (``record_id``, ``cluster``) against the run's ground truth."""
    cw = run.truth["crosswalk"]
    cluster_of = dict(zip(clusters["record_id"].to_list(), clusters["cluster"].to_list(), strict=True))
    ambiguous = set(cw.filter(pl.col("ambiguous"))["record_id"].to_list())
    clean = cw.filter(~pl.col("ambiguous"))
    rows = []
    for label in RESOLVABLE:
        part = clean.filter(pl.col("label") == label)
        recs, ents = part["record_id"].to_list(), part["entity"].to_list()
        cl = [cluster_of.get(r, r) for r in recs]
        tp = _pair_counts(Counter(zip(cl, ents, strict=True)))
        pred = _pair_counts(Counter(cl))
        true = _pair_counts(Counter(ents))
        p = tp / pred if pred else 1.0
        r = tp / true if true else 1.0
        by_entity, by_cluster = defaultdict(set), defaultdict(set)
        for c, e in zip(cl, ents, strict=True):
            by_entity[e].add(c)
            by_cluster[c].add(e)
        rows.append({
            "label": label,
            "records": len(recs),
            "entities": len(by_entity),
            "precision": round(p, 3),
            "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "entities_split": sum(len(v) > 1 for v in by_entity.values()),
            "false_merges": sum(len(v) > 1 for v in by_cluster.values()),
            "ambiguous_records": sum(1 for x in ambiguous if x.split(":")[1] == label.lower()),
        })  # fmt: skip
    return {"matching": pl.DataFrame(rows), "paths": path_recovery(run, cluster_of)}


def path_recovery(run: GraphRun, cluster_of: dict[str, str]) -> dict:
    """Compound -> target -> disease paths: how many of the clean graph's the resolved graph has.

    A resolved node stands for the entity most of its records stand for.
    """
    cw = run.truth["crosswalk"]
    votes: dict[str, Counter] = defaultdict(Counter)
    for rid, ent in zip(cw["record_id"].to_list(), cw["entity"].to_list(), strict=True):
        votes[cluster_of.get(rid, rid)][ent] += 1
    entity_of_cluster = {c: v.most_common(1)[0][0] for c, v in votes.items()}

    def resolve(col: pl.Series) -> list[str | None]:
        return [entity_of_cluster.get(cluster_of.get(x, x)) for x in col.to_list()]

    def cluster(col: pl.Series) -> list[str]:
        return [cluster_of.get(x, x) for x in col.to_list()]

    e = run.tables.edges
    # The join happens on the gene *cluster*: a path exists only if the chemistry source's
    # gene node and the literature's gene node were resolved together.
    tg = pl.DataFrame({"cpd": resolve(e["TARGETS"][SOURCE]), "gene": cluster(e["TARGETS"][TARGET])})
    aw = pl.DataFrame({
        "gene": cluster(e["ASSOCIATED_WITH"][SOURCE]), "dis": resolve(e["ASSOCIATED_WITH"][TARGET]),
    })  # fmt: skip
    found = {(a, b) for a, b in tg.join(aw, on="gene").select("cpd", "dis").iter_rows() if a and b}

    ce = run.truth["canonical_edges"]
    ctg = ce.filter(pl.col("relation") == "TARGETS").select(pl.col("from").alias("cpd"), pl.col("to").alias("gene"))
    caw = ce.filter(pl.col("relation") == "ASSOCIATED_WITH").select(
        pl.col("from").alias("gene"), pl.col("to").alias("dis")
    )
    truth = set(ctg.join(caw, on="gene").select("cpd", "dis").iter_rows())
    hit = len(found & truth)
    return {
        "true_paths": len(truth),
        "recovered": hit,
        "recall": round(hit / len(truth), 3) if truth else 1.0,
        "spurious": len(found - truth),
    }


def _names(run: GraphRun, label: str) -> pl.DataFrame:
    f = run.tables.nodes[label]
    return f.select(ID, ASSERTED_BY, pl.col(NAME_FIELD[label]).alias("name"))


def baseline(run: GraphRun, method: str) -> pl.DataFrame:
    """A resolution that uses only what the sources show. ``method``: none, exact,
    normalized or dictionary."""
    out = []
    for label in RESOLVABLE:
        f = _names(run, label)
        ids, names = f[ID].to_list(), f["name"].to_list()
        if method == "none":
            keys = ids
        elif method == "exact":
            keys = [f"{label}|{n}" for n in names]
        else:
            keys = [f"{label}|{normalize(n)}" for n in names]
            if method == "dictionary":
                lookup = _dictionary(run, label)
                keys = [lookup.get(normalize(n), k) for n, k in zip(names, keys, strict=True)]
        out.append(pl.DataFrame({"record_id": ids, "cluster": keys}))
    if method not in ("none", "exact", "normalized", "dictionary"):
        raise ValueError(f"unknown baseline {method!r}")
    return pl.concat(out)


def _dictionary(run: GraphRun, label: str) -> dict[str, str]:
    """Every name the authority source lists for an entity, pointing at that authority record.

    First come, first served: when an alias is also another gene's symbol, whichever was
    read first wins, which is how a naive lookup merges two genes.
    """
    lookup: dict[str, str] = {}
    nodes = run.tables.nodes[label]
    if label == "Gene":
        reg = nodes.filter(pl.col(ASSERTED_BY) == "gene_registry")
        for r in reg.iter_rows(named=True):
            for n in [r["symbol"], *(r["previous_symbols"] or "").split("|"), *(r["alias_symbols"] or "").split("|")]:
                if n:
                    lookup.setdefault(normalize(n), f"{label}|{normalize(r['symbol'])}")
    elif label == "Disease":
        ont = nodes.filter(pl.col(ASSERTED_BY) == "disease_ontology")
        for r in ont.iter_rows(named=True):
            for n in [r["name"], *(r["synonyms"] or "").split("|")]:
                if n:
                    lookup.setdefault(normalize(n), f"{label}|{normalize(r['name'])}")
    return lookup


def resolution_report(run: GraphRun) -> pl.DataFrame:
    """Every baseline, every label: F1, splits, false merges; and path recall."""
    rows = []
    for method in ("none", "exact", "normalized", "dictionary"):
        res = evaluate_resolution(run, baseline(run, method))
        for r in res["matching"].iter_rows(named=True):
            rows.append({"baseline": method, **r})
        paths = res["paths"]
        rows.append({
            "baseline": method, "label": "paths (compound -> target -> disease)",
            "records": paths["true_paths"], "entities": paths["true_paths"],
            "precision": round(paths["recovered"] / max(paths["recovered"] + paths["spurious"], 1), 3),
            "recall": paths["recall"], "f1": None, "entities_split": None,
            "false_merges": paths["spurious"], "ambiguous_records": None,
        })  # fmt: skip
    return pl.DataFrame(rows)
