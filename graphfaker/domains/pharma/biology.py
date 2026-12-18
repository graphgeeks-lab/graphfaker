"""The biology underneath the knowledge graph, and what the graph sees of it.

Three layers, drawn in order:

1. **Structure.** Genes sit in pathways (a primary one and, for the hub
   genes, several), interact with each other mostly inside their pathway,
   and diseases form an ontology per therapeutic area.
2. **Mechanisms**, the truth. Each disease is driven by a handful of genes
   drawn from a *module* of its area's pathways; a subtype inherits part of
   its parent's module and genes. Nothing in the graph states this.
3. **Observation.** The ``ASSOCIATED_WITH`` edges are the part of the truth
   somebody found, plus what they found wrongly. What gets found depends on
   how well-studied a gene is (``study_bias``), noise associations come from
   the same bias, and *hype mechanisms* (a fashionable pathway's genes
   written up against a disease they do not drive) look like mechanisms in
   every way the literature can show.

The hidden links (true, unobserved) are the ground truth for link prediction,
and the observed edges' mechanism labels are the ground truth for telling a
causal association from an artefact.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from graphfaker.backends.tables import ID, SOURCE, TARGET
from graphfaker.domains.pharma.config import PharmaConfig
from graphfaker.domains.pharma.entities import AREA, JOURNAL_WEIGHTS, JOURNALS

#: Kinds of gene-disease pair, as the truth records them.
DRIVER = "driver"
MODIFIER = "modifier"
HYPED = "hyped"
NOISE = "noise"

#: Where an association's evidence comes from, and how each kind of pair
#: tends to be evidenced. Causal genes show up in genetics; artefacts show
#: up in expression studies and text mining. ``evidence_blend`` mixes the
#: rows toward their average.
SOURCES = [
    "genetic_association",
    "somatic_mutation",
    "rare_variant",
    "animal_model",
    "expression",
    "text_mining",
]
SOURCE_MIX = {
    DRIVER: [0.30, 0.15, 0.15, 0.15, 0.10, 0.15],
    MODIFIER: [0.25, 0.08, 0.07, 0.15, 0.20, 0.25],
    NOISE: [0.05, 0.02, 0.03, 0.05, 0.45, 0.40],
    HYPED: [0.05, 0.03, 0.02, 0.12, 0.28, 0.50],
}
#: Beta parameters of an association's curated score, by kind.
SCORE_BETA = {DRIVER: (7.0, 3.0), MODIFIER: (5.0, 4.0), NOISE: (2.0, 5.0), HYPED: (4.5, 3.5)}
POOLED_BETA = (4.5, 4.0)
#: How much more observable a driver is than a modifier.
ROLE_VISIBILITY = {DRIVER: 1.4, MODIFIER: 0.75}
#: Hype is literature: a hyped pair is almost always written up, and
#: written up a lot.
HYPE_OBSERVED = 0.9
HYPE_LITERATURE = 3.0
PPI_METHODS = ["two_hybrid", "affinity_capture", "co_crystal", "co_expression"]
#: Share of a gene's PPI partners drawn from its own primary pathway.
INTRA_PATHWAY = 0.6


@dataclass
class Mechanism:
    """The genes behind one disease, or a cluster of literature pretending."""

    mechanism_id: str
    disease: int
    pathways: list[int]
    genes: dict[int, str]
    is_causal: bool


@dataclass
class Biology:
    """Index-space view of the drawn biology, for the later stages."""

    hub: np.ndarray
    study: np.ndarray
    primary: np.ndarray
    pathway_genes: list[np.ndarray]
    gene_pathways: list[set[int]]
    disease_area: np.ndarray
    disease_parent: np.ndarray
    prevalence: np.ndarray
    modules: list[list[int]]
    mechanisms: list[Mechanism] = field(default_factory=list)
    #: (disease, gene) -> (mechanism index, role) for the true pairs only.
    truth: dict[tuple[int, int], tuple[int, str]] = field(default_factory=dict)


# ------------------------------------------------------------------ structure


def gene_weights(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Hubness and study intensity, correlated but not the same thing.

    Hub genes interact with many others and sit in many pathways; studied
    genes are the ones papers are about. They correlate (people study what
    seems central) without being equal, which is what lets popularity and
    biology be told apart at all.
    """
    log_hub = rng.normal(0.0, 1.0, size=n)
    hub = np.exp(log_hub)
    study = np.exp(0.7 * log_hub + rng.normal(0.0, 0.8, size=n))
    return hub, study


def pathway_membership(
    rng: np.random.Generator, genes: pl.DataFrame, pathways: pl.DataFrame, hub: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray], list[set[int]], pl.DataFrame]:
    """Each gene's primary pathway, extra memberships for hubs, as edges."""
    n_genes, n_pw = genes.height, pathways.height
    size = rng.lognormal(0.0, 0.8, size=n_pw)
    primary = rng.choice(n_pw, size=n_genes, p=size / size.sum())
    # Every pathway has at least two genes, or a module could be empty.
    seeded = min(n_genes, 2 * n_pw)
    primary[rng.permutation(n_genes)[:seeded]] = np.tile(np.arange(n_pw), 2)[:seeded]

    extra = np.minimum(rng.poisson(0.8 * hub / hub.mean()), 6)
    sources = np.concatenate([np.arange(n_genes), np.repeat(np.arange(n_genes), extra)])
    targets = np.concatenate([primary, rng.choice(n_pw, size=int(extra.sum()), p=size / size.sum())])
    pairs = np.unique(np.stack([sources, targets], axis=1), axis=0)

    gene_pathways: list[set[int]] = [set() for _ in range(n_genes)]
    for g, p in pairs.tolist():
        gene_pathways[g].add(p)
    members: list[list[int]] = [[] for _ in range(n_pw)]
    for g, p in pairs.tolist():
        members[p].append(g)
    pathway_genes = [np.asarray(sorted(m), dtype=np.int64) for m in members]

    gene_ids = genes[ID].to_numpy()
    pw_ids = pathways[ID].to_numpy()
    edges = pl.DataFrame(
        {
            SOURCE: gene_ids[pairs[:, 0]],
            TARGET: pw_ids[pairs[:, 1]],
            "is_primary": primary[pairs[:, 0]] == pairs[:, 1],
        }
    )
    return primary, pathway_genes, gene_pathways, edges


def interactions(
    rng: np.random.Generator,
    genes: pl.DataFrame,
    hub: np.ndarray,
    primary: np.ndarray,
    pathway_genes: list[np.ndarray],
    per_gene: float,
) -> pl.DataFrame:
    """Protein-protein interactions: hub-weighted, mostly within a pathway.

    Undirected, written once with ``source < target`` in index order.
    """
    n = genes.height
    m = int(n * per_gene / 2)
    if m == 0:
        return pl.DataFrame({SOURCE: [], TARGET: [], "confidence": [], "method": []},
                            schema={SOURCE: pl.String, TARGET: pl.String, "confidence": pl.Float64, "method": pl.String})
    weights = hub / hub.sum()
    sources = rng.choice(n, size=m, p=weights)
    targets = rng.choice(n, size=m, p=weights)
    inside = rng.random(m) < INTRA_PATHWAY
    for p in np.unique(primary[sources[inside]]):
        rows = np.flatnonzero(inside & (primary[sources] == p))
        pool = pathway_genes[p]
        if len(pool) < 2:
            continue
        w = hub[pool] / hub[pool].sum()
        targets[rows] = pool[rng.choice(len(pool), size=len(rows), p=w)]
    a, b = np.minimum(sources, targets), np.maximum(sources, targets)
    keep = a != b
    pairs = np.unique(np.stack([a[keep], b[keep]], axis=1), axis=0)
    ids = genes[ID].to_numpy()
    k = len(pairs)
    return pl.DataFrame(
        {
            SOURCE: ids[pairs[:, 0]],
            TARGET: ids[pairs[:, 1]],
            "confidence": np.round(rng.beta(5.0, 2.0, size=k), 3),
            "method": rng.choice(
                PPI_METHODS, size=k, p=[0.3, 0.4, 0.05, 0.25]
            ),
        }
    )


def ontology(
    rng: np.random.Generator, diseases: pl.DataFrame
) -> tuple[np.ndarray, pl.DataFrame]:
    """A disease hierarchy per therapeutic area, built preferentially.

    About one disease in seven is a root; the rest are subtypes of an
    earlier disease in the same area, picked in proportion to how many
    subtypes it already has, so a few umbrella diseases end up with many.
    """
    area = diseases[AREA].to_numpy()
    parent = np.full(diseases.height, -1, dtype=np.int64)
    for a in np.unique(area):
        members = np.flatnonzero(area == a)
        children = np.zeros(len(members))
        for i in range(1, len(members)):
            if rng.random() < 0.15:
                continue
            w = 1.0 + children[:i]
            j = int(rng.choice(i, p=w / w.sum()))
            parent[members[i]] = members[j]
            children[j] += 1
    ids = diseases[ID].to_numpy()
    child = np.flatnonzero(parent >= 0)
    edges = pl.DataFrame({SOURCE: ids[child], TARGET: ids[parent[child]]})
    return parent, edges


# ------------------------------------------------------------------ mechanisms


def mechanisms(
    rng: np.random.Generator, config: PharmaConfig, bio: Biology, pathway_area: np.ndarray
) -> None:
    """The causal genes of every disease, then the hype that imitates them."""
    n_pw = len(bio.pathway_genes)
    size = np.array([len(g) for g in bio.pathway_genes], dtype=float)
    area_pathways = {a: np.flatnonzero(pathway_area == a) for a in np.unique(pathway_area)}
    gpd = config.genes_per_disease

    for d in range(len(bio.disease_area)):
        pool = area_pathways.get(int(bio.disease_area[d]))
        if pool is None or len(pool) == 0:
            pool = np.arange(n_pw)
        parent = int(bio.disease_parent[d])
        if parent >= 0 and rng.random() < 0.6:
            module = [bio.modules[parent][0]]
            if rng.random() < 0.5:
                module.append(int(rng.choice(pool)))
        else:
            k = min(len(pool), 1 + int(rng.poisson(0.6)))
            module = rng.choice(pool, size=k, replace=False, p=size[pool] / size[pool].sum()).tolist()
        module = list(dict.fromkeys(int(p) for p in module))
        bio.modules.append(module)

        candidates = np.unique(np.concatenate([bio.pathway_genes[p] for p in module]))
        n_true = max(2, int(np.rint(rng.lognormal(np.log(gpd) - 0.18, 0.6))))
        chosen: list[int] = []
        if parent >= 0:
            # Causal mechanisms are appended in disease order, so a disease's
            # own mechanism is at its index, and a parent always comes first.
            inherited = list(bio.mechanisms[parent].genes)
            chosen = [g for g in inherited if rng.random() < 0.5][:n_true]
        rest = np.setdiff1d(candidates, chosen)
        need = min(n_true - len(chosen), len(rest))
        if need > 0:
            w = np.sqrt(bio.hub[rest])
            chosen += rng.choice(rest, size=need, replace=False, p=w / w.sum()).tolist()
        n_drivers = max(1, int(np.rint(0.4 * len(chosen))))
        genes = {int(g): (DRIVER if i < n_drivers else MODIFIER) for i, g in enumerate(chosen)}
        index = len(bio.mechanisms)
        bio.mechanisms.append(Mechanism(f"mech_{index}", d, module, genes, True))
        for g, role in genes.items():
            bio.truth[(d, g)] = (index, role)

    # Hype: a disease written up against a big, fashionable pathway it does
    # not belong to, through that pathway's best-studied genes.
    n_hype = int(np.rint(config.profile.hype_ratio * len(bio.disease_area)))
    fashion = size**1.5 / (size**1.5).sum()
    prevalence = bio.prevalence / bio.prevalence.sum()
    for _ in range(n_hype):
        d = int(rng.choice(len(prevalence), p=prevalence))
        p = int(rng.choice(n_pw, p=fashion))
        if p in bio.modules[d]:
            continue
        pool = np.array([g for g in bio.pathway_genes[p] if (d, int(g)) not in bio.truth], dtype=np.int64)
        if len(pool) == 0:
            continue
        k = min(len(pool), int(rng.integers(2, 5)))
        w = bio.study[pool] ** 1.5
        genes = rng.choice(pool, size=k, replace=False, p=w / w.sum()).tolist()
        index = len(bio.mechanisms)
        bio.mechanisms.append(Mechanism(f"mech_{index}", d, [p], {int(g): HYPED for g in genes}, False))


# ------------------------------------------------------------------ observation


@dataclass
class Observation:
    """What the knowledge graph records about gene-disease pairs."""

    #: One row per observed pair: disease, gene, kind, mechanism index or -1.
    observed: pl.DataFrame
    #: True pairs nobody observed: disease, gene, role, mechanism index.
    hidden: pl.DataFrame


def observe(rng: np.random.Generator, config: PharmaConfig, bio: Biology) -> Observation:
    profile = config.profile
    pairs = list(bio.truth.items())
    d = np.array([k[0] for k, _ in pairs], dtype=np.int64)
    g = np.array([k[1] for k, _ in pairs], dtype=np.int64)
    mech = np.array([v[0] for _, v in pairs], dtype=np.int64)
    role = np.array([v[1] for _, v in pairs])

    raw = (bio.study[g] / bio.study.mean()) ** profile.study_bias
    raw *= np.where(role == DRIVER, ROLE_VISIBILITY[DRIVER], ROLE_VISIBILITY[MODIFIER])
    p = np.clip(profile.observed_fraction * raw / raw.mean(), 0.02, 0.97)
    seen = rng.random(len(p)) < p

    rows = {
        "disease": d[seen].tolist(),
        "gene": g[seen].tolist(),
        "kind": role[seen].tolist(),
        "mechanism": mech[seen].tolist(),
    }
    hidden = pl.DataFrame(
        {"disease": d[~seen], "gene": g[~seen], "role": role[~seen], "mechanism": mech[~seen]},
        schema={"disease": pl.Int64, "gene": pl.Int64, "role": pl.String, "mechanism": pl.Int64},
    )

    taken = set(bio.truth)
    for index, m in enumerate(bio.mechanisms):
        if m.is_causal:
            continue
        for gene in m.genes:
            if (m.disease, gene) in taken or rng.random() >= HYPE_OBSERVED:
                continue
            taken.add((m.disease, gene))
            rows["disease"].append(m.disease)
            rows["gene"].append(gene)
            rows["kind"].append(HYPED)
            rows["mechanism"].append(index)

    n_noise = int(np.rint(profile.noise_rate * int(seen.sum())))
    gw = bio.study ** max(profile.study_bias, 0.5)
    gw = gw / gw.sum()
    dw = np.sqrt(bio.prevalence)
    dw = dw / dw.sum()
    attempts = 0
    while n_noise > 0 and attempts < 20:
        attempts += 1
        dd = rng.choice(len(dw), size=2 * n_noise, p=dw)
        gg = rng.choice(len(gw), size=2 * n_noise, p=gw)
        for a, b in zip(dd.tolist(), gg.tolist(), strict=True):
            if n_noise == 0:
                break
            if (a, b) in taken:
                continue
            taken.add((a, b))
            rows["disease"].append(a)
            rows["gene"].append(b)
            rows["kind"].append(NOISE)
            rows["mechanism"].append(-1)
            n_noise -= 1

    observed = pl.DataFrame(rows, schema={"disease": pl.Int64, "gene": pl.Int64, "kind": pl.String, "mechanism": pl.Int64})
    return Observation(observed=observed, hidden=hidden)


def association_edges(
    rng: np.random.Generator,
    config: PharmaConfig,
    bio: Biology,
    obs: Observation,
    genes: pl.DataFrame,
    diseases: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``ASSOCIATED_WITH`` (gene -> disease) with its evidence attributes.

    Rows are shuffled before ``evidence_id`` is assigned, so neither the id
    nor the row order says which rows were planted.
    """
    frame = obs.observed.sample(fraction=1.0, shuffle=True, seed=int(rng.integers(2**31)))
    n = frame.height
    kind = frame["kind"].to_numpy()
    gene = frame["gene"].to_numpy()
    disease = frame["disease"].to_numpy()
    blend = config.profile.evidence_blend

    own = np.empty(n)
    for k, (a, b) in SCORE_BETA.items():
        rows = kind == k
        own[rows] = rng.beta(a, b, size=int(rows.sum()))
    score = (1 - blend) * own + blend * rng.beta(*POOLED_BETA, size=n)

    pooled = np.mean([SOURCE_MIX[k] for k in SOURCE_MIX], axis=0)
    source = np.empty(n, dtype=object)
    for k, mix in SOURCE_MIX.items():
        rows = np.flatnonzero(kind == k)
        own_draw = rng.choice(SOURCES, size=len(rows), p=mix)
        pooled_draw = rng.choice(SOURCES, size=len(rows), p=pooled / pooled.sum())
        source[rows] = np.where(rng.random(len(rows)) < blend, pooled_draw, own_draw)

    study = bio.study[gene] / bio.study.mean()
    prev = bio.prevalence[disease] / np.median(bio.prevalence)
    lam = 2.0 + 6.0 * study**0.7 * prev**0.3
    # Hype is over-written, and that is a giveaway: at blend 0 a hyped pair
    # has HYPE_LITERATURE times the papers; at blend 1, no more than anyone.
    hype_boost = 1.0 + (HYPE_LITERATURE - 1.0) * (1.0 - blend)
    lam = np.where(kind == HYPED, lam * hype_boost, lam)
    # Noise and hype gather on well-studied genes and common diseases, so
    # their literature volume says what they are. Blending draws a share of
    # them from the causal edges' volume instead.
    causal_rows = np.flatnonzero((kind == DRIVER) | (kind == MODIFIER))
    other_rows = np.flatnonzero((kind == NOISE) | (kind == HYPED))
    if len(causal_rows) and len(other_rows):
        swap = other_rows[rng.random(len(other_rows)) < blend]
        lam[swap] = lam[rng.choice(causal_rows, size=len(swap))]
    growth = config.literature_growth
    evidence_count = np.minimum(1 + rng.poisson(lam * growth), int(300 * growth))
    span = config.last_year - config.first_year
    first = config.first_year + np.floor(span * rng.beta(2.5, 1.2, size=n)).astype(np.int64)

    gene_ids = genes[ID].to_numpy()
    disease_ids = diseases[ID].to_numpy()
    evidence_id = np.array([f"ev_{i}" for i in range(n)])
    edges = pl.DataFrame(
        {
            SOURCE: gene_ids[gene],
            TARGET: disease_ids[disease],
            "evidence_id": evidence_id,
            "score": np.round(score, 3),
            "source_type": source.astype(str),
            "evidence_count": evidence_count,
            "first_reported": first,
        }
    )
    # The index-space view, for the literature and the pipeline.
    observed = frame.with_columns(
        pl.Series("evidence_id", evidence_id),
        pl.Series("evidence_count", evidence_count),
        pl.Series("first_reported", first),
        pl.Series("score", np.round(score, 3)),
    )
    return edges, observed


# ------------------------------------------------------------------ literature


def _unique_pairs(pairs: np.ndarray, n: int) -> np.ndarray:
    """``np.unique(pairs, axis=0)`` for a second column below ``n``, as one sort of integers."""
    keys = np.sort(pairs[:, 0] * n + pairs[:, 1])
    keys = keys[np.r_[True, keys[1:] != keys[:-1]]]
    return np.stack([keys // n, keys % n], axis=1)


def literature(
    rng: np.random.Generator,
    config: PharmaConfig,
    bio: Biology,
    observed: pl.DataFrame,
    hidden: pl.DataFrame,
    genes: pl.DataFrame,
    diseases: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Publications and what they mention.

    Every observed association has ``evidence_count`` papers that mention
    both its gene and its disease. A hidden association sometimes has a
    paper or two as well (somebody noticed and nobody curated it), which is
    the faint trace a literature-aware link predictor can find. Background
    papers mention genes in proportion to how studied they are and a disease
    now and then, which produces co-mentions that mean nothing.
    """
    pubs_gene: list[np.ndarray] = []
    pubs_disease: list[np.ndarray] = []
    years: list[np.ndarray] = []

    counts = observed["evidence_count"].to_numpy()
    start = observed["first_reported"].to_numpy()
    growth = config.literature_growth
    total = int(counts.sum())
    paper = np.arange(total)
    pubs_gene.append(np.stack([paper, np.repeat(observed["gene"].to_numpy(), counts)], axis=1))
    pubs_disease.append(np.stack([paper, np.repeat(observed["disease"].to_numpy(), counts)], axis=1))
    first = np.repeat(start, counts)
    years.append(first + np.floor((config.last_year - first + 1) * rng.random(total)).astype(np.int64))
    at = total

    if hidden.height:
        traced = rng.random(hidden.height) < config.profile.literature_trace
        k = np.where(traced, 1 + rng.poisson(0.6 * growth, size=hidden.height), 0)
        n = int(k.sum())
        paper = at + np.arange(n)
        pubs_gene.append(np.stack([paper, np.repeat(hidden["gene"].to_numpy(), k)], axis=1))
        pubs_disease.append(np.stack([paper, np.repeat(hidden["disease"].to_numpy(), k)], axis=1))
        years.append(config.first_year + np.floor((config.last_year - config.first_year + 1) * rng.beta(3, 1.2, size=n)).astype(np.int64))
        at += n

    # Reviews of a disease's biology: the disease and a few genes from its
    # module pathways, causal or not. This is why co-mention alone cannot
    # tell a driver from its pathway neighbours.
    n_rev = int(3 * len(bio.modules) * growth)
    reviewed = rng.choice(len(bio.prevalence), size=n_rev, p=bio.prevalence / bio.prevalence.sum())
    rev_gene_rows = []
    for i, d in enumerate(reviewed.tolist()):
        pool = np.unique(np.concatenate([bio.pathway_genes[p] for p in bio.modules[d]]))
        k = min(len(pool), int(rng.integers(2, 5)))
        w = bio.study[pool] / bio.study[pool].sum()
        for g in rng.choice(pool, size=k, replace=False, p=w).tolist():
            rev_gene_rows.append((at + i, g))
    if rev_gene_rows:
        pubs_gene.append(np.asarray(rev_gene_rows, dtype=np.int64))
    pubs_disease.append(np.stack([at + np.arange(n_rev), reviewed], axis=1))
    years.append(config.first_year + np.floor((config.last_year - config.first_year + 1) * rng.beta(3, 1.2, size=n_rev)).astype(np.int64))
    at += n_rev

    n_bg = int(2 * len(bio.study) * growth)
    per = 1 + rng.poisson(0.8, size=n_bg)
    paper = at + np.repeat(np.arange(n_bg), per)
    gw = bio.study / bio.study.sum()
    pubs_gene.append(np.stack([paper, rng.choice(len(gw), size=len(paper), p=gw)], axis=1))
    with_disease = np.flatnonzero(rng.random(n_bg) < 0.5)
    dw = bio.prevalence / bio.prevalence.sum()
    pubs_disease.append(np.stack([at + with_disease, rng.choice(len(dw), size=len(with_disease), p=dw)], axis=1))
    years.append(config.first_year + np.floor((config.last_year - config.first_year + 1) * rng.beta(3, 1.2, size=n_bg)).astype(np.int64))
    at += n_bg

    # Number papers in a random order so the id says nothing about why the
    # paper exists.
    relabel = rng.permutation(at)
    pub_ids = np.array([f"pub_{i}" for i in range(at)])
    year = np.concatenate(years)
    order = np.argsort(relabel)
    publications = pl.DataFrame(
        {
            ID: pub_ids,
            "year": year[order],
            "journal": rng.choice(JOURNALS, size=at, p=np.array(JOURNAL_WEIGHTS) / sum(JOURNAL_WEIGHTS)),
            "citations": np.floor(rng.lognormal(2.0, 1.3, size=at)).astype(np.int64),
        }
    )
    pg, pd_ = np.concatenate(pubs_gene), np.concatenate(pubs_disease)
    # Number first, then sort: rows left in the order papers were drawn put the papers behind
    # hidden links in one block, right after those behind the observed ones.
    pg[:, 0], pd_[:, 0] = relabel[pg[:, 0]], relabel[pd_[:, 0]]
    pg, pd_ = _unique_pairs(pg, len(bio.study)), _unique_pairs(pd_, len(bio.prevalence))
    gene_ids = genes[ID].to_numpy()
    disease_ids = diseases[ID].to_numpy()
    mentions_gene = pl.DataFrame({SOURCE: pub_ids[pg[:, 0]], TARGET: gene_ids[pg[:, 1]]})
    mentions_disease = pl.DataFrame({SOURCE: pub_ids[pd_[:, 0]], TARGET: disease_ids[pd_[:, 1]]})
    return publications, mentions_gene, mentions_disease
