"""The pharma knowledge graph as it arrives: several sources, no resolution.

A drug maker's R&D graph is assembled from many sources (AbbVie's ARCH harmonises over
200). Each one names the same gene, disease, compound or company its own way, keeps its own
identifiers, lags behind the others, leaves fields empty and sometimes gets them wrong.
Loading them side by side gives a graph in which one compound is four nodes, a renamed gene
is two, and a question that crosses sources (which disease does this compound's target
drive?) quietly returns less than it should. That, more than scale, is what breaks a demo
built on clean fake data when real data arrives.

This module keeps the clean pharma graph as the hidden truth and projects it through seven
simulated sources, each a role rather than a real database:

============================  =====================================================  ==========
source                        what it holds, and how it names things                  modelled on
============================  =====================================================  ==========
``gene_registry``             every gene: current symbol, previous and alias          HGNC
                              symbols. The authority, and nearly clean.
``genome_db``                 genes, interactions, pathway membership. An older       Ensembl
                              snapshot: renamed genes often appear under their
                              previous symbol.
``disease_ontology``          every disease, its synonyms, the disease hierarchy.     MONDO
``literature_miner``          gene-disease associations and paper mentions, text-     a text-mining
                              mined: one node per *string*, so one gene can be         vendor
                              several nodes and one ambiguous alias can be two genes.
``chem_db``                   compounds and their targets; INN once a compound        ChEMBL
                              reaches phase 3, otherwise a code name.
``pipeline_tracker``          clinical compounds, their developers, approvals;        a pipeline
                              company names as the vendor writes them.                 database
``trial_registry``            trials, with compound, condition, sponsor and sites     ClinicalTrials.gov
                              written as free text, as each trial's sponsor wrote it.
============================  =====================================================  ==========

Pathways, publications, protein classes, therapeutic areas and trials stay single nodes:
reference data, not the subject of resolution.

**What is planted, and declared** (``mess``: ``low``, ``medium`` or ``high``): renamed genes,
alias symbols, aliases that collide with another gene's symbol, disease synonyms and
inverted names, compound code-name formats and INNs, company and site name variants,
renamed sponsors, missing values, conflicting values and rare typos. Every one is in the
ground truth. They are declared failure modes, not a measured error model: synthetic
corruption is known to be far easier than real error (see ``graphfaker.corpus``), so use
this to find out *whether* an app or a matcher copes with each kind of mess, not to predict
its production accuracy.

**The ground truth** (``truth/``):

* ``crosswalk``: every source record, the canonical entity it stands for, how it was
  written and in which form (``current``, ``previous``, ``alias``, ``synonym``, ``variant``,
  ``renamed``, ``code``, ``inn``, ``typo``). A record that stands for two entities (an
  ambiguous alias) has a row for each, with ``ambiguous`` set.
* ``conflicts``: every attribute a source got wrong, with the true value.
* ``entities``: the canonical entities.
* ``canonical_edges``: the clean graph's edges between resolvable entities, to score what a
  resolution recovers.
* ``links``: the pharma pack's link-prediction ground truth, in canonical ids.

The clean graph itself is ``graphfaker generate pharma`` with the same seed and options.
"""

from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from graphfaker import __version__
from graphfaker.backends.tables import ID, SOURCE, TARGET, GraphTables
from graphfaker.domains.pharma.config import Hardness, PharmaConfig
from graphfaker.domains.pharma.entities import gene_symbols
from graphfaker.domains.pharma.generate import generate as generate_clean
from graphfaker.engine.run import GraphRun, Manifest
from graphfaker.logger import logger

#: Node labels that sources describe differently and that need resolving.
RESOLVABLE = ("Gene", "Disease", "Compound", "Sponsor", "Site")
#: The attribute each resolvable label is named by.
NAME_FIELD = {"Gene": "symbol", "Disease": "name", "Compound": "name", "Sponsor": "name", "Site": "name"}
#: Where a provenance column goes. ``source`` is taken: it is an edge endpoint.
ASSERTED_BY = "asserted_by"

SOURCES = {
    "gene_registry": "every gene, current, previous and alias symbols (HGNC-like authority)",
    "genome_db": "genes, interactions and pathway membership from an older snapshot (Ensembl-like)",
    "disease_ontology": "every disease, synonyms and hierarchy (MONDO-like)",
    "literature_miner": "text-mined associations and mentions, one node per string",
    "chem_db": "compounds and targets; INN from phase 3, code names before (ChEMBL-like)",
    "pipeline_tracker": "clinical compounds, developers and approvals, vendor-written company names",
    "trial_registry": "trials with compound, condition, sponsor and sites as free text",
}


class MessProfile(BaseModel):
    """How messy the sources are. Every rate is a declared assumption."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Share of genes with a previous symbol (renamed since some source's snapshot).
    renamed_genes: float = Field(ge=0.0, le=1.0)
    #: Mean alias symbols per gene in the registry.
    aliases_per_gene: float = Field(ge=0.0, le=10.0)
    #: Share of genes with an alias that is another gene's symbol or alias.
    alias_collision: float = Field(ge=0.0, le=1.0)
    #: In the older genome snapshot, chance a renamed gene still carries its old symbol.
    stale: float = Field(ge=0.0, le=1.0)
    #: Synonyms per disease in the ontology.
    synonyms_per_disease: float = Field(ge=0.0, le=6.0)
    #: Chance a company or site is written as a variant (suffix, abbreviation, case).
    org_variant: float = Field(ge=0.0, le=1.0)
    #: Share of sponsors renamed (rebrand or acquisition) during the period.
    renamed_sponsors: float = Field(ge=0.0, le=1.0)
    #: Chance a free-text source writes a name in a non-canonical form.
    free_text: float = Field(ge=0.0, le=1.0)
    #: Chance a non-name attribute is missing.
    missing: float = Field(ge=0.0, le=1.0)
    #: Chance a non-name attribute is wrong.
    conflict: float = Field(ge=0.0, le=1.0)
    #: Chance a text-mined name has a typo.
    typo: float = Field(ge=0.0, le=1.0)


MESS_PROFILES: dict[str, MessProfile] = {
    "low": MessProfile(
        renamed_genes=0.05, aliases_per_gene=1.0, alias_collision=0.01, stale=0.5,
        synonyms_per_disease=1.0, org_variant=0.2, renamed_sponsors=0.05, free_text=0.2,
        missing=0.05, conflict=0.01, typo=0.001,
    ),
    "medium": MessProfile(
        renamed_genes=0.12, aliases_per_gene=2.0, alias_collision=0.03, stale=0.7,
        synonyms_per_disease=2.0, org_variant=0.4, renamed_sponsors=0.10, free_text=0.4,
        missing=0.15, conflict=0.03, typo=0.003,
    ),
    "high": MessProfile(
        renamed_genes=0.20, aliases_per_gene=3.0, alias_collision=0.06, stale=0.9,
        synonyms_per_disease=3.0, org_variant=0.6, renamed_sponsors=0.20, free_text=0.6,
        missing=0.30, conflict=0.08, typo=0.01,
    ),
}  # fmt: skip


class PharmaSourcesConfig(PharmaConfig):
    """The pharma options, plus how messy the sources are."""

    model_config = ConfigDict(extra="forbid")

    mess: Hardness = "medium"

    @property
    def mess_profile(self) -> MessProfile:
        return MESS_PROFILES[self.mess]


# ------------------------------------------------------------------ surface forms

_SUFFIXES = ["Inc", "Inc.", "LLC", "Ltd", "PLC", "Group", "Corp", "Pharmaceuticals", "Therapeutics"]
_SITE_ABBREV = [
    ("University", "Univ."), ("Hospital", "Hosp."), ("Medical Center", "Med. Ctr."),
    ("General", "Gen."), ("Saint", "St."), ("Research Institute", "Res. Inst."),
]  # fmt: skip
_INN_HEAD = ["ali", "bri", "cal", "dor", "eli", "fos", "ga", "imo", "lu", "mo", "nor", "pal",
             "ra", "sel", "ta", "vo", "za", "be", "ke", "ri"]  # fmt: skip
_INN_MID = ["ti", "ne", "ra", "mi", "so", "lo", "de", "pa", "ve", "zu"]
_INN_STEM = {
    "small_molecule": ["tinib", "stat", "parib", "ciclib", "lisib"],
    "antibody": ["umab", "zumab", "ximab"],
    "peptide": ["tide", "relin"],
    "oligonucleotide": ["rsen", "siran"],
    "cell_therapy": ["leucel", "gene"],
}


def _typo(s: str, rng: np.random.Generator) -> str:
    if len(s) < 4:
        return s
    i = int(rng.integers(1, len(s) - 1))
    op = int(rng.integers(3))
    if op == 0:
        return s[:i] + s[i + 1] + s[i] + s[i + 2 :]  # swap neighbours
    if op == 1:
        return s[:i] + s[i + 1 :]  # drop
    return s[:i] + s[i] + s[i:]  # double


def _org_variant(name: str, rng: np.random.Generator) -> str:
    words = name.replace(",", "").split()
    op = int(rng.integers(5))
    if op == 0 and words and words[-1].rstrip(".") in {s.rstrip(".") for s in _SUFFIXES}:
        return " ".join(words[:-1])  # suffix dropped
    if op == 1:
        return f"{name} {rng.choice(_SUFFIXES)}"  # suffix added
    if op == 2 and " and " in name:
        return name.replace(" and ", " & ")
    if op == 3 and len(words) >= 3:
        return "".join(w[0] for w in words if w[0].isalpha()).upper()  # initials
    return name.upper()


def _site_variant(name: str, rng: np.random.Generator) -> str:
    hits = [(a, b) for a, b in _SITE_ABBREV if a in name]
    if hits and rng.random() < 0.7:
        a, b = hits[int(rng.integers(len(hits)))]
        return name.replace(a, b)
    return name.upper() if rng.random() < 0.5 else name.replace(" ", "  ", 1)


def _disease_synonym(name: str, rng: np.random.Generator) -> str:
    words = name.split()
    op = int(rng.integers(4))
    if op == 0 and len(words) >= 2:
        return f"{words[-1]}, {' '.join(words[:-1])}"  # inverted, as in a clinical vocabulary
    if op == 1:
        return f"{name} (disorder)"
    if op == 2 and len(words) >= 2:
        return "-".join(words)
    if len(words) >= 2:
        return "".join(w[0] for w in words).upper()  # an abbreviation: short, and it collides
    return name.capitalize()


def _code_variant(code: str, rng: np.random.Generator) -> str:
    m = re.match(r"([A-Za-z]+)-?0*(\d+)$", code)
    if not m:
        return code
    prefix, digits = m.group(1), m.group(2)
    op = int(rng.integers(3))
    if op == 0:
        return f"{prefix}{int(digits):06d}"  # no hyphen
    if op == 1:
        return f"{prefix}-{int(digits)}"  # leading zeros dropped
    return code.lower()


class _Names:
    """Every surface form each canonical entity can be written in."""

    def __init__(self, rng: np.random.Generator, tables: dict[str, pl.DataFrame], mess: MessProfile, years):
        from faker import Faker

        g = tables["Gene"]
        self.gene_ids = g[ID].to_list()
        self.symbol = dict(zip(self.gene_ids, g["symbol"].to_list(), strict=True))
        taken = set(self.symbol.values())
        n = len(self.gene_ids)
        renamed = rng.random(n) < mess.renamed_genes
        n_alias = rng.poisson(mess.aliases_per_gene, n)
        fresh = iter(s for s in gene_symbols(rng, int(2 * n + n_alias.sum() + 10)) if s not in taken)
        self.previous = {gid: [next(fresh)] if renamed[i] else [] for i, gid in enumerate(self.gene_ids)}
        self.aliases = {gid: [next(fresh) for _ in range(n_alias[i])] for i, gid in enumerate(self.gene_ids)}
        # A collision: one gene's alias is another gene's symbol or alias. Real, common, and
        # the reason a dictionary lookup on aliases merges genes that are not the same.
        for gid in self.gene_ids:
            if n > 1 and rng.random() < mess.alias_collision:
                other = self.gene_ids[int(rng.integers(n))]
                if other != gid:
                    pool = [self.symbol[other], *self.aliases[other]]
                    self.aliases[gid].append(pool[int(rng.integers(len(pool)))])

        d = tables["Disease"]
        self.disease_name = dict(zip(d[ID].to_list(), d["name"].to_list(), strict=True))
        self.synonyms = {}
        for did, name in self.disease_name.items():
            k = int(rng.poisson(mess.synonyms_per_disease))
            syns = {_disease_synonym(name, rng) for _ in range(k)} - {name}
            self.synonyms[did] = sorted(syns)

        c = tables["Compound"]
        self.code = dict(zip(c[ID].to_list(), c["name"].to_list(), strict=True))
        self.phase = dict(zip(c[ID].to_list(), c["max_phase"].to_list(), strict=True))
        modality = dict(zip(c[ID].to_list(), c["modality"].to_list(), strict=True))
        self.inn: dict[str, str] = {}
        used: set[str] = set()
        for cid, ph in self.phase.items():
            if ph >= 2:
                for _ in range(20):
                    stem = _INN_STEM.get(modality[cid], ["mab"])
                    inn = str(rng.choice(_INN_HEAD)) + str(rng.choice(_INN_MID)) + str(rng.choice(stem))
                    if inn not in used:
                        used.add(inn)
                        self.inn[cid] = inn
                        break

        s = tables["Sponsor"]
        self.sponsor_name = dict(zip(s[ID].to_list(), s["name"].to_list(), strict=True))
        fake = Faker()
        fake.seed_instance(int(rng.integers(2**31)))
        self.sponsor_new: dict[str, tuple[str, int]] = {}
        lo, hi = years
        for sid in self.sponsor_name:
            if rng.random() < mess.renamed_sponsors:
                self.sponsor_new[sid] = (
                    f"{fake.last_name()} {rng.choice(['Therapeutics', 'Biosciences', 'Pharma'])}",
                    int(rng.integers(lo + (hi - lo) // 3, hi)),
                )
        si = tables["Site"]
        self.site_name = dict(zip(si[ID].to_list(), si["name"].to_list(), strict=True))

    def sponsor_at(self, sid: str, year: int | None) -> tuple[str, str]:
        """(name, form) a sponsor went by in ``year``; ``None`` means now."""
        new = self.sponsor_new.get(sid)
        if new and (year is None or year >= new[1]):
            return new[0], "renamed"
        return self.sponsor_name[sid], "current"


# ------------------------------------------------------------------ records


class _Records:
    """Source records, their crosswalk to the truth, and the conflicts planted on them."""

    def __init__(self, rng: np.random.Generator, mess: MessProfile):
        self.rng, self.mess = rng, mess
        self.rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.index: dict[tuple[str, str, str], str] = {}
        self.entities: dict[str, dict[str, str]] = defaultdict(dict)  # record -> entity -> form
        self.written: dict[str, str] = {}
        self.label_of: dict[str, str] = {}
        self.source_of: dict[str, str] = {}
        self.conflicts: list[dict[str, str]] = []

    def get(
        self,
        src: str,
        label: str,
        key: str,
        entity: str,
        written: str,
        form: str,
        attrs: dict[str, Any] | None = None,
        messy: dict[str, list] | None = None,
    ) -> str:
        """The record ``src`` holds under ``key``, created on first sight.

        A second entity arriving under a key already taken is the source conflating two
        things (an ambiguous alias): the record keeps both in the crosswalk.
        """
        k = (src, label, key)
        rid = self.index.get(k)
        if rid is None:
            rid = f"{src}:{label.lower()}:{len(self.rows[label])}"
            self.index[k] = rid
            row = {ID: rid, ASSERTED_BY: src, "source_key": key, NAME_FIELD[label]: written}
            row.update(self._mess(rid, attrs or {}, messy or {}))
            self.rows[label].append(row)
            self.written[rid], self.label_of[rid], self.source_of[rid] = written, label, src
        self.entities[rid].setdefault(entity, form)
        return rid

    def _mess(self, rid: str, attrs: dict[str, Any], pools: dict[str, list]) -> dict[str, Any]:
        out = dict(attrs)
        for field, pool in pools.items():
            true = out.get(field)
            if true is None:
                continue
            u = self.rng.random()
            if u < self.mess.missing:
                out[field] = None
            elif u < self.mess.missing + self.mess.conflict:
                choices = [v for v in pool if v != true]
                if choices:
                    wrong = choices[int(self.rng.integers(len(choices)))]
                    out[field] = wrong
                    self.conflicts.append({"record": rid, "attribute": field, "written": str(wrong), "true": str(true)})
        return out

    def shuffle(self, rng: np.random.Generator) -> dict[str, str]:
        """Renumber every record in a random order and sort each table by the new number.

        Records are created source by source in canonical order, so their sequence numbers
        and their row positions both said which entity they were (``gene_registry:gene:0``
        was ``gene_0``). Returns the old id -> new id map, for the edges.
        """
        relabel: dict[str, str] = {}
        for label, rows in self.rows.items():
            order = rng.permutation(len(rows))
            for row, n in zip(rows, order.tolist(), strict=True):
                new = f"{row[ASSERTED_BY]}:{label.lower()}:{n}"
                relabel[row[ID]] = new
                row[ID] = new
            self.rows[label] = [rows[i] for i in np.argsort(order)]
        self.index = {k: relabel[v] for k, v in self.index.items()}
        self.entities = defaultdict(dict, {relabel[k]: v for k, v in self.entities.items()})
        self.written = {relabel[k]: v for k, v in self.written.items()}
        self.label_of = {relabel[k]: v for k, v in self.label_of.items()}
        self.source_of = {relabel[k]: v for k, v in self.source_of.items()}
        for c in self.conflicts:
            c["record"] = relabel[c["record"]]
        return relabel

    def crosswalk(self) -> pl.DataFrame:
        rows = []
        for rid, ents in self.entities.items():
            for ent, form in ents.items():
                rows.append({
                    "record_id": rid, "entity": ent, "label": self.label_of[rid],
                    ASSERTED_BY: self.source_of[rid], "written": self.written[rid],
                    "form": form, "ambiguous": len(ents) > 1,
                })  # fmt: skip
        return pl.DataFrame(rows)


def _pick_gene_form(names: _Names, gid: str, rng: np.random.Generator, mess: MessProfile) -> tuple[str, str]:
    """How free text writes a gene: mostly its symbol, sometimes an alias or an old symbol."""
    u = rng.random()
    if u < mess.free_text * 0.6 and names.aliases[gid]:
        written, form = names.aliases[gid][int(rng.integers(len(names.aliases[gid])))], "alias"
    elif u < mess.free_text and names.previous[gid]:
        written, form = names.previous[gid][0], "previous"
    else:
        written, form = names.symbol[gid], "current"
    if rng.random() < mess.typo:
        written, form = _typo(written, rng), "typo"
    return written, form


def _pick_disease_form(names: _Names, did: str, rng: np.random.Generator, mess: MessProfile, typo=True):
    if rng.random() < mess.free_text and names.synonyms[did]:
        written, form = names.synonyms[did][int(rng.integers(len(names.synonyms[did])))], "synonym"
    else:
        written, form = names.disease_name[did], "current"
    if typo and rng.random() < mess.typo:
        written, form = _typo(written, rng), "typo"
    return written, form


def _pick_compound_form(names: _Names, cid: str, rng: np.random.Generator, mess: MessProfile, prefer_inn: float):
    inn = names.inn.get(cid)
    if inn and rng.random() < prefer_inn:
        return inn, "inn"
    if rng.random() < mess.free_text:
        return _code_variant(names.code[cid], rng), "code"
    return names.code[cid], "current"


def _maybe(rng: np.random.Generator, p: float, value: str, variant) -> tuple[str, str]:
    if rng.random() < p:
        v = variant(value, rng)
        if v != value:
            return v, "variant"
    return value, "current"


# ------------------------------------------------------------------ the run


def generate_sources(
    config: PharmaSourcesConfig | None = None,
    *,
    seed: int | None = None,
    workers: int = 1,
    **overrides,
) -> GraphRun:
    """The pharma knowledge graph as seven unresolved sources, with the ground truth."""
    config = PharmaSourcesConfig(**{**(config.model_dump() if config else {}), **overrides})
    mess = config.mess_profile
    clean = generate_clean(PharmaConfig(**config.model_dump(exclude={"mess"})), seed=seed, workers=workers)
    rng = np.random.default_rng(None if seed is None else [int(seed), 1729])
    # Keys and record ids come from a stream of their own, so numbering them took no draw
    # from the mess above. Each source numbers its own keys: numbers taken from the canonical
    # order let a resolver join the registry and the genome snapshot by the digits alone,
    # renamed genes included, which no two real databases allow.
    key_rng = np.random.default_rng(None if seed is None else [int(seed), 1729, 2])

    def numbering(n: int) -> list[int]:
        return (key_rng.permutation(n) + 1).tolist()

    t, e = clean.tables.nodes, clean.tables.edges
    names = _Names(rng, t, mess, (config.first_year, config.last_year))
    rec = _Records(rng, mess)
    out_edges: dict[str, list[pl.DataFrame]] = defaultdict(list)

    def edges(rel: str, frame: pl.DataFrame, src: str) -> None:
        out_edges[rel].append(frame.with_columns(pl.lit(src).alias(ASSERTED_BY)))

    chromosomes = sorted(set(t["Gene"]["chromosome"].to_list()))
    areas = sorted(set(t["Disease"]["therapeutic_area"].to_list()))
    countries = sorted(set(t["Site"]["country"].to_list()))
    kinds = sorted(set(t["Sponsor"]["kind"].to_list()))
    gene_rows = {r[ID]: r for r in t["Gene"].iter_rows(named=True)}
    dis_rows = {r[ID]: r for r in t["Disease"].iter_rows(named=True)}
    cpd_rows = {r[ID]: r for r in t["Compound"].iter_rows(named=True)}
    site_rows = {r[ID]: r for r in t["Site"].iter_rows(named=True)}
    spn_rows = {r[ID]: r for r in t["Sponsor"].iter_rows(named=True)}

    # 1. gene_registry: the authority. Every gene, its current symbol, its history.
    reg: dict[str, str] = {}
    gr_key = numbering(len(names.gene_ids))
    for i, gid in enumerate(names.gene_ids):
        g = gene_rows[gid]
        reg[gid] = rec.get(
            "gene_registry", "Gene", f"GR:{gr_key[i]}", gid, names.symbol[gid], "current",
            {"previous_symbols": "|".join(names.previous[gid]) or None,
             "alias_symbols": "|".join(names.aliases[gid]) or None,
             "protein_class": g["protein_class"], "chromosome": g["chromosome"]},
        )  # fmt: skip
    hpc = e["HAS_PROTEIN_CLASS"]
    edges("HAS_PROTEIN_CLASS", hpc.with_columns(pl.col(SOURCE).replace_strict(reg)), "gene_registry")

    # 2. genome_db: an older snapshot. Most genes; renamed ones often under the old symbol.
    gdb: dict[str, str] = {}
    gdb_key = numbering(len(names.gene_ids))
    for i, gid in enumerate(names.gene_ids):
        if rng.random() > 0.95:
            continue
        g = gene_rows[gid]
        if names.previous[gid] and rng.random() < mess.stale:
            written, form = names.previous[gid][0], "previous"
        else:
            written, form = names.symbol[gid], "current"
        gdb[gid] = rec.get(
            "genome_db", "Gene", f"GDB{gdb_key[i]:07d}", gid, written, form,
            {"chromosome": g["chromosome"], "length_kb": g["length_kb"]},
            {"chromosome": chromosomes, "length_kb": [round(x, 1) for x in rng.uniform(1, 200, 20)]},
        )  # fmt: skip
    for rel in ("PARTICIPATES_IN", "INTERACTS_WITH"):
        f = e[rel].filter(pl.col(SOURCE).is_in(list(gdb)))
        if rel == "INTERACTS_WITH":
            f = f.filter(pl.col(TARGET).is_in(list(gdb)))
            f = f.with_columns(pl.col(TARGET).replace_strict(gdb))
        edges(rel, f.with_columns(pl.col(SOURCE).replace_strict(gdb)), "genome_db")

    # 3. disease_ontology: every disease, its synonyms, the hierarchy.
    dont: dict[str, str] = {}
    do_key = numbering(len(names.disease_name))
    for i, did in enumerate(names.disease_name):
        dont[did] = rec.get(
            "disease_ontology", "Disease", f"DO:{do_key[i]:06d}", did, names.disease_name[did], "current",
            {"synonyms": "|".join(names.synonyms[did]) or None,
             "therapeutic_area": dis_rows[did]["therapeutic_area"]},
            {"therapeutic_area": areas},
        )  # fmt: skip
    edges(
        "SUBCLASS_OF",
        e["SUBCLASS_OF"].with_columns(pl.col(SOURCE).replace_strict(dont), pl.col(TARGET).replace_strict(dont)),
        "disease_ontology",
    )
    edges("IN_AREA", e["IN_AREA"].with_columns(pl.col(SOURCE).replace_strict(dont)), "disease_ontology")

    # 4. literature_miner: one node per string, as a text-mining pipeline emits them.
    def lit_gene(gid: str) -> str:
        written, form = _pick_gene_form(names, gid, rng, mess)
        return rec.get("literature_miner", "Gene", written, gid, written, form)

    def lit_disease(did: str) -> str:
        written, form = _pick_disease_form(names, did, rng, mess)
        return rec.get("literature_miner", "Disease", written, did, written, form)

    assoc = e["ASSOCIATED_WITH"]
    edges(
        "ASSOCIATED_WITH",
        assoc.with_columns(
            pl.Series(SOURCE, [lit_gene(x) for x in assoc[SOURCE].to_list()]),
            pl.Series(TARGET, [lit_disease(x) for x in assoc[TARGET].to_list()]),
        ),
        "literature_miner",
    )
    for rel, fn in (("MENTIONS_GENE", lit_gene), ("MENTIONS_DISEASE", lit_disease)):
        f = e[rel]
        edges(rel, f.with_columns(pl.Series(TARGET, [fn(x) for x in f[TARGET].to_list()])), "literature_miner")

    # 5. chem_db: every compound; targets named by their current symbol.
    chem: dict[str, str] = {}
    chem_key = numbering(len(names.code))
    for i, cid in enumerate(names.code):
        c = cpd_rows[cid]
        inn = names.inn.get(cid)
        written, form = (inn, "inn") if inn and names.phase[cid] >= 3 else (names.code[cid], "current")
        chem[cid] = rec.get(
            "chem_db", "Compound", f"CHEM{chem_key[i]:07d}", cid, written, form,
            {"modality": c["modality"], "molecular_weight": c["molecular_weight"], "logp": c["logp"]},
            {"molecular_weight": [round(x, 1) for x in rng.uniform(150, 900, 20)],
             "logp": [round(x, 2) for x in rng.uniform(-2, 7, 20)]},
        )  # fmt: skip
    tg = e["TARGETS"]
    edges("TARGETS", tg.with_columns(
        pl.col(SOURCE).replace_strict(chem),
        pl.Series(TARGET, [rec.get("chem_db", "Gene", names.symbol[g], g, names.symbol[g], "current")
                           for g in tg[TARGET].to_list()]),
    ), "chem_db")  # fmt: skip

    # 6. pipeline_tracker: compounds in the clinic and a share of the rest, their developers
    #    under today's company names, and approvals.
    def tracker_sponsor(sid: str) -> str:
        name, form = names.sponsor_at(sid, None)
        written, vform = _maybe(rng, mess.org_variant, name, _org_variant)
        return rec.get(
            "pipeline_tracker",
            "Sponsor",
            written,
            sid,
            written,
            form if vform == "current" else vform,
            {"kind": spn_rows[sid]["kind"]},
            {"kind": kinds},
        )

    covered = {cid for cid, ph in names.phase.items() if ph >= 1 or rng.random() < 0.3}
    track: dict[str, str] = {}

    def tracker_cpd(cid: str) -> str:
        if cid not in track:
            written, form = _pick_compound_form(names, cid, rng, mess, prefer_inn=0.8)
            track[cid] = rec.get(
                "pipeline_tracker", "Compound", written, cid, written, form, {"max_phase": names.phase[cid]}
            )
        return track[cid]

    dev = e["DEVELOPS"].filter(pl.col(TARGET).is_in(list(covered)))
    sponsor_rec: dict[str, str] = {}

    def tracker_dev(sid: str) -> str:
        if sid not in sponsor_rec:  # the tracker writes each company one way
            sponsor_rec[sid] = tracker_sponsor(sid)
        return sponsor_rec[sid]

    edges(
        "DEVELOPS",
        dev.with_columns(
            pl.Series(SOURCE, [tracker_dev(s) for s in dev[SOURCE].to_list()]),
            pl.Series(TARGET, [tracker_cpd(c) for c in dev[TARGET].to_list()]),
        ),
        "pipeline_tracker",
    )
    tr = e["TREATS"]

    def tracker_disease(did: str) -> str:
        written, form = _pick_disease_form(names, did, rng, mess, typo=False)
        return rec.get("pipeline_tracker", "Disease", written, did, written, form)

    edges(
        "TREATS",
        tr.with_columns(
            pl.Series(SOURCE, [tracker_cpd(c) for c in tr[SOURCE].to_list()]),
            pl.Series(TARGET, [tracker_disease(d) for d in tr[TARGET].to_list()]),
        ),
        "pipeline_tracker",
    )

    # 7. trial_registry: each trial written by its sponsor, as free text, in its own year.
    year = dict(zip(t["Trial"][ID].to_list(), t["Trial"]["start_year"].to_list(), strict=True))
    phase = dict(zip(t["Trial"][ID].to_list(), t["Trial"]["phase"].to_list(), strict=True))

    def reg_cpd(trial: str, cid: str) -> str:
        written, form = _pick_compound_form(names, cid, rng, mess, prefer_inn=0.9 if phase[trial] >= 2 else 0.0)
        return rec.get("trial_registry", "Compound", written, cid, written, form)

    def reg_condition(did: str) -> str:
        written, form = _pick_disease_form(names, did, rng, mess, typo=False)
        return rec.get("trial_registry", "Disease", written, did, written, form)

    def reg_sponsor(trial: str, sid: str) -> str:
        name, form = names.sponsor_at(sid, year[trial])
        written, vform = _maybe(rng, mess.org_variant, name, _org_variant)
        return rec.get("trial_registry", "Sponsor", written, sid, written, form if vform == "current" else vform)

    def reg_site(sid: str) -> str:
        s = site_rows[sid]
        written, form = _maybe(rng, mess.org_variant, names.site_name[sid], _site_variant)
        return rec.get(
            "trial_registry",
            "Site",
            written,
            sid,
            written,
            form,
            {"country": s["country"], "enrollment_rate": s["enrollment_rate"]},
            {"country": countries},
        )

    for rel, fn in (
        ("TESTS", lambda tr_, x: reg_cpd(tr_, x)),
        ("STUDIES", lambda tr_, x: reg_condition(x)),
        ("SPONSORED_BY", lambda tr_, x: reg_sponsor(tr_, x)),
        ("RUN_AT", lambda tr_, x: reg_site(x)),
    ):
        f = e[rel]
        edges(rel, f.with_columns(
            pl.Series(TARGET, [fn(a, b) for a, b in zip(f[SOURCE].to_list(), f[TARGET].to_list(), strict=True)])
        ), "trial_registry")  # fmt: skip

    # Assemble. Reference data passes through as single nodes; record ids are renumbered, and
    # edge rows shuffled, so neither an id nor a row position says which entity a record is.
    relabel = rec.shuffle(key_rng)
    nodes = {label: pl.DataFrame(rec.rows[label], infer_schema_length=None) for label in RESOLVABLE}
    for label in ("Pathway", "ProteinClass", "TherapeuticArea", "Trial", "Publication"):
        nodes[label] = t[label].with_columns(pl.lit("reference").alias(ASSERTED_BY))
    graph_edges = {}
    for rel, parts in out_edges.items():
        edges = pl.concat(parts, how="diagonal_relaxed").with_columns(
            pl.col(SOURCE).replace(relabel), pl.col(TARGET).replace(relabel)
        )
        graph_edges[rel] = edges[key_rng.permutation(edges.height)]
    graph = GraphTables(nodes=nodes, edges=graph_edges)

    resolvable_edges = ("ASSOCIATED_WITH", "TARGETS", "DEVELOPS", "TREATS", "TESTS", "STUDIES",
                        "SPONSORED_BY", "RUN_AT", "INTERACTS_WITH", "SUBCLASS_OF")  # fmt: skip
    truth = {
        "crosswalk": rec.crosswalk(),
        "conflicts": pl.DataFrame(
            rec.conflicts, schema={"record": pl.String, "attribute": pl.String, "written": pl.String, "true": pl.String}
        ),
        "entities": pl.concat(
            [
                t[label].select(
                    pl.col(ID).alias("entity"), pl.lit(label).alias("label"), pl.col(NAME_FIELD[label]).alias("name")
                )
                for label in RESOLVABLE
            ]
        ),
        "canonical_edges": pl.concat(
            [
                e[rel].select(pl.lit(rel).alias("relation"), pl.col(SOURCE).alias("from"), pl.col(TARGET).alias("to"))
                for rel in resolvable_edges
            ]
        ),
        "links": clean.truth["links"],
    }
    counts = {label: f.height for label, f in nodes.items()}
    logger.info(
        "pharma-sources: %s records over %d genes, %d diseases, %d compounds; %d ambiguous; %d conflicts",
        {k: counts[k] for k in RESOLVABLE},
        t["Gene"].height,
        t["Disease"].height,
        t["Compound"].height,
        int(truth["crosswalk"].filter(pl.col("ambiguous"))["record_id"].n_unique()),
        len(rec.conflicts),
    )
    manifest = Manifest(
        schema_name="pharma-sources",
        schema_digest=clean.manifest.schema_digest,
        seed=seed,
        shard_size=clean.manifest.shard_size,
        graphfaker_version=__version__,
        created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        node_counts=counts,
        edge_counts={k: f.height for k, f in graph_edges.items()},
        extra={
            "pharma_sources": config.model_dump(mode="json"),
            "sources": SOURCES,
            "mess": mess.model_dump(),
        },
    )
    return GraphRun(schema=clean.schema, tables=graph, manifest=manifest, truth=truth)
