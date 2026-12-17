"""Compounds, their targets, and the clinical pipeline that tests them.

The pipeline acts on what the knowledge graph *shows*, not on the truth: a
series is pointed at a target because the target has observed disease
associations, and a lead goes to the clinic for a disease the target is
observed against. Whether the trials succeed depends on the truth. A
program built on a causal driver succeeds about as often as its area
allows and more; one built on noise or hype mostly fails in phase 2. That
is the real-world finding (genetically supported targets succeed about
twice as often) and it is what makes trial outcomes evidence about
mechanisms.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import polars as pl

from graphfaker.backends.tables import ID, SOURCE, TARGET
from graphfaker.domains.pharma.biology import DRIVER, MODIFIER, Biology
from graphfaker.domains.pharma.config import PharmaConfig
from graphfaker.domains.pharma.entities import AREA, DRUGGABILITY, PROMISCUITY
from graphfaker.engine.events import cumulative_weights, weighted_distinct

#: How a program's chance in phases 2 and 3 scales with what its target
#: really has to do with the disease.
CAUSAL_LIFT = {DRIVER: 1.45, MODIFIER: 1.0, None: 0.3}
PHASE1_PASS = 0.68
#: Sites per trial by phase: Poisson mean on top of a minimum.
SITES_BY_PHASE = {1: (1, 1.0), 2: (2, 5.0), 3: (5, 18.0)}
#: Memory for the prepared off-target weights, which are kept per target gene.
OFF_TARGET_CACHE_BYTES = 64_000_000
SPONSOR_SIZE = {"large_pharma": 8.0, "biotech": 1.0, "academic": 0.5, "government": 0.4}
TRIAL_STATUSES = ["recruiting", "completed", "terminated"]
TRIAL_OUTCOMES = ["met_primary_endpoint", "failed_efficacy", "failed_safety"]
ACTIONS = {
    "enzyme": ["inhibitor"],
    "kinase": ["inhibitor"],
    "gpcr": ["antagonist", "agonist"],
    "ion_channel": ["blocker", "opener"],
    "transporter": ["inhibitor"],
    "nuclear_receptor": ["agonist", "antagonist", "modulator"],
    "other": ["modulator", "inhibitor", "degrader"],
}


@dataclass
class Pipeline:
    compounds: pl.DataFrame
    trials: pl.DataFrame
    edges: dict[str, pl.DataFrame]
    #: compound index -> primary target gene index, for clinical leads.
    leads: dict[int, int]
    #: (compound, disease) pairs that were tested in a trial.
    tested: set[tuple[int, int]]


def build(
    rng: np.random.Generator,
    config: PharmaConfig,
    bio: Biology,
    tables: dict[str, pl.DataFrame],
    observed: pl.DataFrame,
    area_params: list[dict],
) -> Pipeline:
    genes, compounds, diseases = tables["Gene"], tables["Compound"], tables["Disease"]
    sites, sponsors = tables["Site"], tables["Sponsor"]
    n_genes, n_cpd = genes.height, compounds.height
    pclass = np.asarray(genes["protein_class"].to_list())
    druggable = np.array([DRUGGABILITY[c] for c in pclass])

    # Observed disease degree of every gene: what a target team sees.
    seen_degree = np.bincount(observed["gene"].to_numpy(), minlength=n_genes)

    # Series and their primary targets.
    n_series = min(config.num_series, n_cpd)
    w = druggable * (1.0 + seen_degree) ** 1.2 * np.sqrt(bio.study)
    target_of = rng.choice(n_genes, size=n_series, p=w / w.sum())
    sw = np.array([SPONSOR_SIZE[k] for k in sponsors["kind"].to_list()]) * rng.lognormal(0, 0.8, sponsors.height)
    sponsor_of = rng.choice(sponsors.height, size=n_series, p=sw / sw.sum())

    size = rng.lognormal(0.0, 0.9, size=n_series)
    series = np.concatenate(
        [rng.permutation(n_series), rng.choice(n_series, size=n_cpd - n_series, p=size / size.sum())]
    )[rng.permutation(n_cpd)]

    # Targets: the series' primary target, plus off-targets in its class.
    by_class = {c: np.flatnonzero(pclass == c) for c in np.unique(pclass)}
    largest = max(len(pool) for pool in by_class.values())

    @lru_cache(maxsize=max(1, OFF_TARGET_CACHE_BYTES // (8 * largest)))
    def off_targets(t: int) -> np.ndarray | None:
        pool = by_class[pclass[t]]
        ow = bio.study[pool] * (pool != t)
        return cumulative_weights(ow / ow.sum()) if ow.sum() > 0 else None

    src, dst, pchembl, action, primary_flag = [], [], [], [], []
    for c in range(n_cpd):
        t = int(target_of[series[c]])
        cls = pclass[t]
        actions = ACTIONS[cls]
        src.append(c)
        dst.append(t)
        pchembl.append(min(max(rng.normal(7.2, 0.9), 4.5), 11.0))
        action.append(actions[rng.integers(len(actions))])
        primary_flag.append(True)
        pool = by_class[cls]
        k = min(int(rng.poisson(PROMISCUITY[cls])), len(pool) - 1)
        if k > 0 and (cumulative := off_targets(t)) is not None:
            picks = weighted_distinct(rng, cumulative, bio.study[pool] * (pool != t), k)
            for off in pool[picks].tolist():
                src.append(c)
                dst.append(off)
                pchembl.append(min(max(rng.normal(5.4, 0.7), 4.0), 9.0))
                action.append(actions[rng.integers(len(actions))])
                primary_flag.append(False)
    cpd_ids = compounds[ID].to_numpy()
    gene_ids = genes[ID].to_numpy()
    targets = (
        pl.DataFrame(
            {
                SOURCE: cpd_ids[src],
                TARGET: gene_ids[dst],
                "pchembl": np.round(pchembl, 2),
                "action": action,
                "is_primary": primary_flag,
            }
        )
        .unique(subset=[SOURCE, TARGET], keep="first", maintain_order=True)
    )

    # Clinical programs: a lead per series that goes to the clinic, for one
    # or two diseases its target is observed against.
    by_gene: dict[int, list[tuple[int, float]]] = {}
    for g, d, s in zip(observed["gene"].to_list(), observed["disease"].to_list(), observed["score"].to_list(), strict=True):
        by_gene.setdefault(g, []).append((d, s))
    members: dict[int, list[int]] = {}
    for c, s in enumerate(series.tolist()):
        members.setdefault(s, []).append(c)

    disease_area = bio.disease_area
    area_of_site = sites[AREA].to_numpy()
    site_rate = sites["enrollment_rate"].to_numpy()
    span = config.last_year - config.first_year
    # A trial recruits three times as readily at a site of its own area.
    site_weights = {a: site_rate * np.where(area_of_site == a, 3.0, 1.0) for a in np.unique(disease_area).tolist()}
    site_cumulative = {a: cumulative_weights(w / w.sum()) for a, w in site_weights.items()}

    max_phase = np.zeros(n_cpd, dtype=np.int64)
    leads: dict[int, int] = {}
    tested: set[tuple[int, int]] = set()
    trial_rows: list[dict] = []
    tests, studies, run_at, sponsored, treats = [], [], [], [], []

    for s in range(n_series):
        t = int(target_of[s])
        options = by_gene.get(t)
        if not options or rng.random() >= config.clinical_rate:
            continue
        lead = int(rng.choice(members[s]))
        leads[lead] = t
        ds = np.array([d for d, _ in options])
        dw = np.array([sc for _, sc in options]) * np.sqrt(bio.prevalence[ds])
        k = min(len(ds), 1 + int(rng.random() < 0.3))
        for d in rng.choice(ds, size=k, replace=False, p=dw / dw.sum()).tolist():
            tested.add((lead, d))
            role = bio.truth.get((d, t), (None, None))[1]
            area = int(disease_area[d])
            base = area_params[area]["trial_success"]
            year = config.first_year + 8 + int(rng.integers(0, max(1, span - 8)))
            for phase in (1, 2, 3):
                # The graph was assembled in last_year, so no trial in it starts later.
                year = min(year, config.last_year)
                duration = {1: 1, 2: 2, 3: 3}[phase]
                ongoing = year + duration > config.last_year
                p = PHASE1_PASS if phase == 1 else float(np.clip(base * CAUSAL_LIFT[role], 0.03, 0.95))
                passed = (not ongoing) and rng.random() < p
                trial = len(trial_rows)
                lo, lam = SITES_BY_PHASE[phase]
                n_sites = min(sites.height, lo + int(rng.poisson(lam)))
                chosen = weighted_distinct(rng, site_cumulative[area], site_weights[area], n_sites)
                months = float(rng.uniform(6, 24)) * duration
                enrolled = int(np.rint(site_rate[chosen].sum() * months * rng.uniform(0.6, 1.1)))
                trial_rows.append(
                    {
                        "phase": phase,
                        "start_year": year,
                        "status": "recruiting" if ongoing else ("completed" if passed or phase > 1 else "terminated"),
                        "outcome": None if ongoing else ("met_primary_endpoint" if passed else ("failed_safety" if phase == 1 else "failed_efficacy")),
                        "enrollment": enrolled,
                    }
                )
                tests.append((trial, lead))
                studies.append((trial, d))
                run_at.extend((trial, int(x)) for x in chosen)
                sponsored.append((trial, int(sponsor_of[s])))
                max_phase[lead] = max(max_phase[lead], phase)
                if not passed:
                    break
                year += duration + int(rng.integers(0, 2))
            else:
                if year <= config.last_year:
                    max_phase[lead] = 4
                    treats.append((lead, d, year))

    n_trials = len(trial_rows)
    relabel = rng.permutation(n_trials)
    trial_ids = np.array([f"trial_{i}" for i in range(n_trials)])
    order = np.argsort(relabel)
    schema = {"phase": pl.Int64, "start_year": pl.Int64, "status": pl.String, "outcome": pl.String, "enrollment": pl.Int64}
    trials = pl.DataFrame(trial_rows, schema=schema) if trial_rows else pl.DataFrame(schema=schema)
    trials = trials[order.tolist()] if n_trials else trials
    trials = trials.with_columns(pl.Series(ID, trial_ids)).select([ID, *schema])

    def pairs(rows, left, right):
        if not rows:
            return pl.DataFrame({SOURCE: [], TARGET: []}, schema={SOURCE: pl.String, TARGET: pl.String})
        a = np.array([r[0] for r in rows])
        b = np.array([r[1] for r in rows])
        return pl.DataFrame({SOURCE: left[a], TARGET: right[b]})

    tid = trial_ids[relabel] if n_trials else trial_ids
    edges = {
        "TARGETS": targets,
        "TESTS": pairs(tests, tid, cpd_ids),
        "STUDIES": pairs(studies, tid, diseases[ID].to_numpy()),
        "RUN_AT": pairs(run_at, tid, sites[ID].to_numpy()),
        "SPONSORED_BY": pairs(sponsored, tid, sponsors[ID].to_numpy()),
        "TREATS": pairs(treats, cpd_ids, diseases[ID].to_numpy()).with_columns(
            pl.Series("approved", [r[2] for r in treats], dtype=pl.Int64)
        ),
        "DEVELOPS": pl.DataFrame(
            {SOURCE: sponsors[ID].to_numpy()[sponsor_of[series]], TARGET: cpd_ids}
        ),
    }
    compounds = compounds.with_columns(pl.Series("max_phase", max_phase))
    return Pipeline(compounds=compounds, trials=trials, edges=edges, leads=leads, tested=tested)
