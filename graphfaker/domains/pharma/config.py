"""Options, derived sizes and hardness presets for the pharma knowledge graph.

``scale`` follows the other packs: 1.0 is an R&D knowledge graph the size of
a large company's (the human genome's twenty thousand genes, thousands of
diseases, a hundred thousand compounds) and everything derives from it.

What the pack plants is not a crime but a *mechanism*: the genes that really
drive each disease. The knowledge graph shows only part of it, the part that
was studied, plus associations that are noise and clusters of literature
that look like mechanisms and are not. The hardness dials decide how much of
the biology is visible and how much the visible part is shaped by who
studies what rather than by what is true.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Hardness = Literal["low", "medium", "high"]

#: Sizes at scale 1.0.
BASE_GENES = 20_000
BASE_PATHWAYS = 1_500
BASE_DISEASES = 8_000
BASE_COMPOUNDS = 100_000
BASE_SITES = 15_000
BASE_SPONSORS = 1_500

#: Smallest graph that still has mechanisms to hide: enough genes for a
#: pathway to be more than a pair, and enough diseases for an ontology.
FLOORS = {
    "genes": 60,
    "pathways": 8,
    "diseases": 20,
    "compounds": 60,
    "sites": 10,
    "sponsors": 5,
}

#: Therapeutic areas, in group order. The latent factor's group ``i`` is
#: ``AREAS[i]``, so ``areas=6`` uses the first six.
AREAS = [
    "oncology",
    "immunology",
    "neuroscience",
    "cardiometabolic",
    "infectious disease",
    "respiratory",
    "rare disease",
    "dermatology",
]


class HardnessProfile(BaseModel):
    """What a hardness level does to the knowledge graph.

    The truth (which genes drive which disease) is drawn the same way at
    every level. The dials change only what the graph *shows* of it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Share of true gene-disease associations present as an edge. The rest
    #: are the hidden links a link predictor is asked to find.
    observed_fraction: float = Field(gt=0.0, lt=1.0)
    #: Exponent on a gene's study intensity when deciding what gets
    #: observed. At 0 observation is blind to popularity; above 1 the
    #: well-studied genes take nearly all of it and the hidden links sit on
    #: genes nobody wrote about, which is where a popularity ranking fails.
    study_bias: float = Field(ge=0.0)
    #: Spurious associations per observed true one: the false positives of
    #: expression studies and text mining.
    noise_rate: float = Field(ge=0.0)
    #: Literature-driven pseudo-mechanisms per disease: a fashionable
    #: pathway's genes co-mentioned with a disease they do not drive.
    hype_ratio: float = Field(ge=0.0, le=1.0)
    #: How far the evidence attributes (score, source) of non-causal edges
    #: are drawn from the causal ones' distribution. 0 keeps them apart, 1
    #: makes the attributes useless for telling them apart.
    evidence_blend: float = Field(ge=0.0, le=1.0)
    #: Share of hidden associations that still left a trace in the
    #: literature (a paper co-mentioning them that nobody curated).
    literature_trace: float = Field(ge=0.0, le=1.0)


HARDNESS_PROFILES: dict[str, HardnessProfile] = {
    "low": HardnessProfile(
        observed_fraction=0.75,
        study_bias=0.3,
        noise_rate=0.1,
        hype_ratio=0.0,
        evidence_blend=0.0,
        literature_trace=0.5,
    ),
    "medium": HardnessProfile(
        observed_fraction=0.55,
        study_bias=0.8,
        noise_rate=0.3,
        hype_ratio=0.3,
        evidence_blend=0.5,
        literature_trace=0.25,
    ),
    "high": HardnessProfile(
        observed_fraction=0.4,
        study_bias=1.3,
        noise_rate=0.6,
        hype_ratio=0.6,
        evidence_blend=0.85,
        literature_trace=0.1,
    ),
}


class PharmaConfig(BaseModel):
    """Everything a pharma knowledge graph run needs."""

    model_config = ConfigDict(extra="forbid")

    scale: float = Field(default=0.02, gt=0.0, le=10.0)
    hardness: Hardness = "medium"
    #: What ``scale`` adds above 1.0. ``everything`` adds genes past the number people have.
    #: ``evidence`` stops genes, pathways and diseases at 1.0 and adds only what is known and
    #: done about them: papers, compounds, trials, sites and sponsors. Same thing up to 1.0.
    grow: Literal["everything", "evidence"] = "everything"
    #: Therapeutic areas (latent groups). Diseases, pathways and trial sites
    #: belong to one; a disease's mechanism is drawn from its area's pathways.
    areas: int = Field(default=6, ge=1, le=len(AREAS))
    #: Average number of genes that truly drive a disease.
    genes_per_disease: float = Field(default=5.0, ge=1.0, le=50.0)
    #: Average protein-protein interactions per gene.
    interactions_per_gene: float = Field(default=4.0, ge=0.0, le=50.0)
    #: Compounds per chemical series.
    series_size: float = Field(default=20.0, ge=1.0, le=500.0)
    #: Share of series whose lead enters the clinic.
    clinical_rate: float = Field(default=0.4, ge=0.0, le=1.0)
    #: First year in the literature and the year the graph was assembled.
    first_year: int = Field(default=1995, ge=1950, le=2025)
    last_year: int = Field(default=2026, ge=1951, le=2100)

    @model_validator(mode="after")
    def _years(self) -> PharmaConfig:
        if self.last_year <= self.first_year:
            raise ValueError("last_year must be after first_year")
        return self

    def _count(self, base: int, key: str) -> int:
        return max(FLOORS[key], int(base * self.scale))

    def _biology(self, base: int, key: str) -> int:
        """A count that ``grow="evidence"`` stops at its size at scale 1.0."""
        return min(base, self._count(base, key)) if self.grow == "evidence" else self._count(base, key)

    @property
    def literature_growth(self) -> float:
        """Papers on each gene and disease, relative to the usual number."""
        return max(1.0, self.scale) if self.grow == "evidence" else 1.0

    @property
    def num_genes(self) -> int:
        return self._biology(BASE_GENES, "genes")

    @property
    def num_pathways(self) -> int:
        # Every area needs pathways of its own, or its diseases have no
        # mechanism to draw from.
        return max(2 * self.areas, self._biology(BASE_PATHWAYS, "pathways"))

    @property
    def num_diseases(self) -> int:
        return max(2 * self.areas, self._biology(BASE_DISEASES, "diseases"))

    @property
    def num_compounds(self) -> int:
        return self._count(BASE_COMPOUNDS, "compounds")

    @property
    def num_sites(self) -> int:
        return self._count(BASE_SITES, "sites")

    @property
    def num_sponsors(self) -> int:
        return self._count(BASE_SPONSORS, "sponsors")

    @property
    def num_series(self) -> int:
        return max(3, round(self.num_compounds / self.series_size))

    @property
    def profile(self) -> HardnessProfile:
        return HARDNESS_PROFILES[self.hardness]
