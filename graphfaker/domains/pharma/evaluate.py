"""Scoring link predictors against the ground truth, and what naive ones get.

``run.truth["links"]`` holds the hidden true links with two kinds of
negative each. :func:`evaluate` scores any ranking of those pairs;
:func:`baseline_report` runs the heuristics someone would try first, so a
model has something honest to beat. The point of the hardness levels shows
up here: at ``low`` popularity is a fine predictor, at ``high`` it is
barely better than chance and only the structure (pathways, interactions,
the ontology) still carries the signal.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from graphfaker.backends.tables import SOURCE, TARGET
from graphfaker.engine.run import GraphRun


def auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Area under the ROC curve by ranks, ties averaged. ``None`` when only
    one class is present."""
    labels = labels.astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = pl.Series(scores.astype(float)).rank("average").to_numpy()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Step-wise area under precision-recall, one step per distinct score.

    Tied scores form one threshold, the way scikit-learn computes it, so
    the order rows arrive in cannot help a predictor that ties.
    """
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return None
    scores = scores.astype(float)
    order = np.argsort(-scores, kind="stable")
    s, hits = scores[order], labels[order]
    tp = np.cumsum(hits)
    seen = np.arange(1, len(hits) + 1)
    # The last row of each run of equal scores is the threshold.
    last = np.r_[s[1:] != s[:-1], True]
    tp, seen = tp[last], seen[last]
    recall = tp / n_pos
    precision = tp / seen
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


@dataclass
class Evaluation:
    relation: str
    n_positive: int
    n_negative: int
    auc: float | None
    auc_vs_random: float | None
    auc_vs_hard: float | None
    average_precision: float | None

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def evaluate(run: GraphRun, scores: pl.DataFrame, relation: str = "ASSOCIATED_WITH") -> Evaluation:
    """Score a predictor. ``scores`` has ``source``, ``target`` and ``score``
    columns; pairs it does not score count as the lowest score."""
    links = run.truth["links"].filter(pl.col("relation") == relation)
    joined = links.join(scores.select([SOURCE, TARGET, "score"]), on=[SOURCE, TARGET], how="left").with_columns(
        pl.col("score").fill_null(-np.inf)
    )
    s = joined["score"].to_numpy()
    y = joined["label"].to_numpy()
    kind = joined["kind"].to_numpy()
    rand = y | (kind == "random_negative")
    hard = y | (kind == "hard_negative")
    return Evaluation(
        relation=relation,
        n_positive=int(y.sum()),
        n_negative=int((~y).sum()),
        auc=auc(s, y),
        auc_vs_random=auc(s[rand], y[rand]),
        auc_vs_hard=auc(s[hard], y[hard]),
        average_precision=average_precision(s, y),
    )


# ------------------------------------------------------------------ baselines


def _degree(frame: pl.DataFrame, column: str) -> dict[str, int]:
    counts = frame.group_by(column).len()
    return dict(zip(counts[column].to_list(), counts["len"].to_list(), strict=True))


def _neighbours(frame: pl.DataFrame, undirected: bool = False) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for a, b in zip(frame[SOURCE].to_list(), frame[TARGET].to_list(), strict=True):
        out.setdefault(a, set()).add(b)
        if undirected:
            out.setdefault(b, set()).add(a)
    return out


def heuristics(run: GraphRun) -> dict[str, Callable[[str, str], float]]:
    """Gene-disease scorers built only from the graph, never the truth."""
    e = run.tables.edges
    assoc = e["ASSOCIATED_WITH"]
    gene_degree = _degree(assoc, SOURCE)
    gene_papers = _degree(e["MENTIONS_GENE"], TARGET)
    disease_genes = _neighbours(assoc.select([pl.col(TARGET).alias(SOURCE), pl.col(SOURCE).alias(TARGET)]))
    gene_pathways = _neighbours(e["PARTICIPATES_IN"])
    ppi = _neighbours(e["INTERACTS_WITH"], undirected=True)
    paper_genes = _neighbours(e["MENTIONS_GENE"])
    disease_papers = _neighbours(e["MENTIONS_DISEASE"].select([pl.col(TARGET).alias(SOURCE), pl.col(SOURCE).alias(TARGET)]))
    parent = dict(zip(e["SUBCLASS_OF"][SOURCE].to_list(), e["SUBCLASS_OF"][TARGET].to_list(), strict=True))
    children = _neighbours(e["SUBCLASS_OF"].select([pl.col(TARGET).alias(SOURCE), pl.col(SOURCE).alias(TARGET)]))

    def module_pathways(d: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for g in disease_genes.get(d, ()):
            for p in gene_pathways.get(g, ()):
                counts[p] = counts.get(p, 0) + 1
        return counts

    def relatives(d: str) -> set[str]:
        out = set(children.get(d, ()))
        if d in parent:
            out.add(parent[d])
            out |= children.get(parent[d], set())
        out.discard(d)
        return out

    return {
        "gene_popularity": lambda g, d: gene_degree.get(g, 0),
        "gene_literature": lambda g, d: gene_papers.get(g, 0),
        "co_mentions": lambda g, d: sum(1 for p in disease_papers.get(d, ()) if g in paper_genes.get(p, ())),
        "shared_pathways": lambda g, d: sum(module_pathways(d).get(p, 0) for p in gene_pathways.get(g, ())),
        "ppi_neighbours": lambda g, d: len(ppi.get(g, set()) & disease_genes.get(d, set())),
        "ontology_relatives": lambda g, d: sum(1 for r in relatives(d) if g in disease_genes.get(r, ())),
    }


def baseline_report(run: GraphRun) -> pl.DataFrame:
    """AUC of each naive heuristic on the hidden gene-disease links."""
    links = run.truth["links"].filter(pl.col("relation") == "ASSOCIATED_WITH")
    rows = []
    for name, fn in heuristics(run).items():
        scored = links.with_columns(
            pl.Series("score", [float(fn(g, d)) for g, d in zip(links[SOURCE].to_list(), links[TARGET].to_list(), strict=True)])
        )
        result = evaluate(run, scored.select([SOURCE, TARGET, "score"]))
        rows.append(
            {
                "heuristic": name,
                "auc": result.auc,
                "auc_vs_random": result.auc_vs_random,
                "auc_vs_hard": result.auc_vs_hard,
                "average_precision": result.average_precision,
            }
        )
    return pl.DataFrame(rows)


def evidence_report(run: GraphRun) -> pl.DataFrame:
    """How well each attribute of an observed association separates causal
    from non-causal (noise and hype). An attribute near 0.5 is useless,
    which is what ``evidence_blend`` is for."""
    assoc = run.tables.edges["ASSOCIATED_WITH"]
    causal = run.truth["evidence"].filter(pl.col("is_causal")).select("evidence_id").with_columns(pl.lit(True).alias("y"))
    frame = assoc.join(causal, on="evidence_id", how="left").with_columns(pl.col("y").fill_null(False))
    y = frame["y"].to_numpy()
    rows = []
    for column in ("score", "evidence_count", "first_reported"):
        rows.append({"attribute": column, "auc": auc(frame[column].to_numpy(), y)})
    genetic = frame["source_type"].is_in(["genetic_association", "somatic_mutation", "rare_variant"]).to_numpy()
    rows.append({"attribute": "source_type is genetic", "auc": auc(genetic.astype(float), y)})
    return pl.DataFrame(rows)
