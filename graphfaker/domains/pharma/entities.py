"""Entities of the pharma knowledge graph.

Genes, pathways, diseases, compounds, trial sites and sponsors are declared
as schema node types and drawn by the generic engine. Trials and
publications are not: how many there are is decided by what the drug
pipeline and the literature did, so they are built by :mod:`.pipeline` and
:mod:`.biology`.

**No attribute on any node says what the generator planted.** There is no
``is_driver`` on a gene and no ``causal`` on a pathway. Which genes drive a
disease is in the truth tables only, and the graph shows it the way a real
knowledge graph does: partly, through associations, interactions and what
the drug pipeline achieved.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from graphfaker.backends.tables import ID, SOURCE, TARGET
from graphfaker.domains.pharma.config import AREAS, PharmaConfig
from graphfaker.engine.run import node_pool
from graphfaker.engine.sampling import sample_latent, sample_nodes
from graphfaker.engine.seeding import Streams
from graphfaker.schema import (
    CategorySampler,
    FakerSampler,
    GaussianSampler,
    GraphSchema,
    LatentFactor,
    LognormalSampler,
    NodeType,
    UniformTopology,
)

AREA = "area"

#: Protein classes and how often a gene is one. Druggability is the share of
#: a class that a small molecule or antibody can reach, which decides where
#: chemistry is spent.
PROTEIN_CLASSES = ["enzyme", "kinase", "gpcr", "ion_channel", "transporter", "nuclear_receptor", "other"]
PROTEIN_CLASS_WEIGHTS = [22, 5, 4, 3, 5, 1, 60]
DRUGGABILITY = {
    "enzyme": 0.5,
    "kinase": 0.9,
    "gpcr": 0.9,
    "ion_channel": 0.7,
    "transporter": 0.4,
    "nuclear_receptor": 0.8,
    "other": 0.08,
}
#: The protein classification as a two-level tree, after ChEMBL's: each
#: class a gene is assigned (the leaves above) and its parent, ``None`` at the
#: top. Two top-level classes have no genes of their own and exist because
#: their children need a parent.
PROTEIN_CLASS_TREE: dict[str, str | None] = {
    "enzyme": None,
    "membrane_receptor": None,
    "ion_channel": None,
    "transporter": None,
    "transcription_factor": None,
    "other": None,
    "kinase": "enzyme",
    "gpcr": "membrane_receptor",
    "nuclear_receptor": "transcription_factor",
}
#: Off-target hits per compound by its series' target class: kinase
#: inhibitors are famously promiscuous.
PROMISCUITY = {
    "enzyme": 0.8,
    "kinase": 3.0,
    "gpcr": 1.2,
    "ion_channel": 1.0,
    "transporter": 0.8,
    "nuclear_receptor": 0.6,
    "other": 0.5,
}
CHROMOSOMES = [str(c) for c in range(1, 23)] + ["X", "Y"]
#: Roughly proportional to gene count per chromosome.
CHROMOSOME_WEIGHTS = [10, 6, 5, 4, 4, 5, 5, 3, 4, 4, 6, 5, 2, 3, 3, 4, 6, 1, 7, 3, 1, 2, 4, 0.3]

MODALITIES = ["small_molecule", "antibody", "peptide", "oligonucleotide", "cell_therapy"]
MODALITY_WEIGHTS = [78, 12, 5, 3, 2]
#: Where trial sites are, roughly by share of registered sites.
SITE_COUNTRIES = ["US", "CN", "DE", "FR", "ES", "GB", "IT", "JP", "CA", "PL", "KR", "AU", "BR", "IN"]
SITE_COUNTRY_WEIGHTS = [34, 12, 6, 6, 5, 5, 5, 5, 4, 4, 4, 3, 3, 4]
PATHWAY_SOURCES = ["Reactome", "KEGG", "WikiPathways"]
SPONSOR_KINDS = ["large_pharma", "biotech", "academic", "government"]
SPONSOR_KIND_WEIGHTS = [12, 58, 25, 5]
JOURNALS = [
    "Nature",
    "Science",
    "Cell",
    "Nat Genet",
    "Nat Med",
    "J Clin Invest",
    "Blood",
    "Cancer Res",
    "Neuron",
    "PLoS One",
    "Sci Rep",
    "Hum Mol Genet",
    "J Med Chem",
    "Bioorg Med Chem Lett",
]
JOURNAL_WEIGHTS = [2, 2, 2, 3, 3, 3, 5, 6, 4, 20, 18, 8, 10, 14]

#: Vocabulary for disease and pathway names, by therapeutic area. A name is
#: a label, not a fact: nothing about the mechanism is read from it.
DISEASE_WORDS = {
    "oncology": (["carcinoma", "lymphoma", "leukaemia", "sarcoma", "glioma", "melanoma", "adenocarcinoma"],
                 ["breast", "lung", "colorectal", "pancreatic", "hepatic", "renal", "ovarian", "prostate", "gastric", "b-cell", "myeloid"]),
    "immunology": (["arthritis", "colitis", "lupus", "psoriasis", "vasculitis", "dermatitis", "spondylitis"],
                   ["rheumatoid", "ulcerative", "systemic", "juvenile", "psoriatic", "atopic", "ankylosing"]),
    "neuroscience": (["dementia", "ataxia", "neuropathy", "epilepsy", "dystonia", "palsy", "sclerosis"],
                     ["frontotemporal", "spinocerebellar", "peripheral", "myoclonic", "progressive", "amyotrophic", "focal"]),
    "cardiometabolic": (["cardiomyopathy", "hypertension", "dyslipidaemia", "steatohepatitis", "diabetes", "arrhythmia", "atherosclerosis"],
                        ["hypertrophic", "pulmonary", "familial", "metabolic", "type 2", "ventricular", "coronary"]),
    "infectious disease": (["hepatitis", "pneumonia", "sepsis", "tuberculosis", "infection", "encephalitis", "fever"],
                           ["viral", "bacterial", "fungal", "chronic", "acute", "nosocomial", "latent"]),
    "respiratory": (["asthma", "fibrosis", "bronchitis", "emphysema", "bronchiectasis", "pneumonitis", "sarcoidosis"],
                    ["idiopathic pulmonary", "eosinophilic", "chronic obstructive", "cystic", "allergic", "interstitial", "severe"]),
    "rare disease": (["syndrome", "dystrophy", "storage disease", "deficiency", "anaemia", "atrophy", "dysplasia"],
                     ["congenital", "lysosomal", "muscular", "mitochondrial", "hereditary", "x-linked", "spinal"]),
    "dermatology": (["eczema", "alopecia", "vitiligo", "acne", "urticaria", "hidradenitis", "keratosis"],
                    ["chronic", "areata", "nodular", "spontaneous", "suppurativa", "seborrhoeic", "actinic"]),
}
PATHWAY_WORDS = (
    ["signalling", "cascade", "biosynthesis", "metabolism", "response", "repair", "transport", "activation"],
    ["MAPK", "JAK-STAT", "NF-kB", "Wnt", "Notch", "TGF-beta", "PI3K-AKT", "mTOR", "Hedgehog", "interferon",
     "complement", "cholesterol", "fatty acid", "DNA mismatch", "ubiquitin", "apoptotic", "insulin",
     "T-cell receptor", "Toll-like receptor", "glutamate", "dopamine", "synaptic vesicle", "autophagy",
     "oxidative phosphorylation", "glycolysis", "cell cycle", "hypoxia", "IL-17", "IL-23", "TNF"],
)


def schema(config: PharmaConfig) -> GraphSchema:
    """Node types of the pharma knowledge graph.

    Edges are built by the pack: the graph is a set of linked ontologies
    (genes in pathways, diseases in a hierarchy, compounds on targets) whose
    structure no general topology model expresses.
    """
    area = LatentFactor(
        name=AREA,
        groups=config.areas,
        params={
            # How common an area's diseases are, which drives how much is
            # written about them and how many trials they attract.
            "log_prevalence": GaussianSampler(mean=0.0, sd=0.6),
            # The baseline chance a trial in this area meets its endpoint,
            # before what the target has to do with the disease. Oncology
            # is the low one in practice.
            "trial_success": GaussianSampler(mean=0.55, sd=0.1, low=0.25, high=0.85, decimals=3),
            # How fast an area's sites recruit.
            "log_enrollment": GaussianSampler(mean=2.5, sd=0.4),
        },
    )
    gene = NodeType(
        name="Gene",
        count=config.num_genes,
        id_prefix="gene",
        attributes={
            "protein_class": CategorySampler(values=PROTEIN_CLASSES, weights=PROTEIN_CLASS_WEIGHTS),
            "chromosome": CategorySampler(values=CHROMOSOMES, weights=CHROMOSOME_WEIGHTS),
            "length_kb": LognormalSampler(mu=3.2, sigma=1.1, decimals=1),
        },
    )
    pathway = NodeType(
        name="Pathway",
        count=config.num_pathways,
        id_prefix="pw",
        attributes={
            "source": CategorySampler(values=PATHWAY_SOURCES, weights=[55, 25, 20]),
        },
    )
    disease = NodeType(
        name="Disease",
        count=config.num_diseases,
        id_prefix="dis",
        attributes={
            # Prevalence per 100,000, heavy-tailed: a handful of diseases are
            # common and most are rare.
            "prevalence": LognormalSampler(mu="@area.log_prevalence", sigma=1.8, decimals=2),
        },
    )
    compound = NodeType(
        name="Compound",
        count=config.num_compounds,
        id_prefix="cpd",
        attributes={
            "modality": CategorySampler(values=MODALITIES, weights=MODALITY_WEIGHTS),
            "molecular_weight": GaussianSampler(mean=430.0, sd=90.0, low=150.0, high=900.0, decimals=1),
            "logp": GaussianSampler(mean=3.0, sd=1.4, low=-2.0, high=8.0, decimals=2),
        },
    )
    site = NodeType(
        name="Site",
        count=config.num_sites,
        id_prefix="site",
        attributes={
            "name": FakerSampler(provider="city"),
            "country": CategorySampler(values=SITE_COUNTRIES, weights=SITE_COUNTRY_WEIGHTS),
            # Patients enrolled per trial-month, heavy-tailed within an area:
            # a few sites recruit most of the patients.
            "enrollment_rate": LognormalSampler(mu="@area.log_enrollment", sigma=0.7, decimals=2),
        },
    )
    sponsor = NodeType(
        name="Sponsor",
        count=config.num_sponsors,
        id_prefix="spn",
        attributes={
            "name": FakerSampler(provider="company"),
            "kind": CategorySampler(values=SPONSOR_KINDS, weights=SPONSOR_KIND_WEIGHTS),
        },
    )
    return GraphSchema(
        name="pharma",
        latent=[area],
        nodes=[gene, pathway, disease, compound, site, sponsor],
        topology=UniformTopology(),
    )


def build_nodes(
    config: PharmaConfig, streams: Streams, shard_size: int, workers: int = 1
) -> tuple[dict[str, pl.DataFrame], dict]:
    """Sample every node table and return them with the latent group params."""
    node_schema = schema(config)
    latent = sample_latent(node_schema, streams)
    children = dict(zip((n.name for n in node_schema.nodes), streams.spawn(len(node_schema.nodes))))
    tables: dict[str, pl.DataFrame] = {}
    with node_pool(workers) as executor:
        for node in node_schema.generation_order():
            tables[node.name] = sample_nodes(
                node,
                node_schema,
                latent,
                tables,
                children[node.name],
                shard_size,
                workers=workers,
                executor=executor,
            )
    return {node.name: tables[node.name] for node in node_schema.nodes}, latent


def finish_nodes(
    tables: dict[str, pl.DataFrame], config: PharmaConfig, rng: np.random.Generator
) -> dict[str, pl.DataFrame]:
    """Areas where they mean something, and names that read like the domain.

    The engine writes the latent ``area`` onto every node type. It is real
    metadata on a disease, a pathway and a trial site; on a gene, a compound
    or a sponsor it is not a thing, so it is dropped there. Pathway areas are
    dealt out rather than drawn, so that every area has pathways for its
    diseases' mechanisms to come from.
    """
    for label in ("Gene", "Compound", "Sponsor"):
        if AREA in tables[label].columns:
            tables[label] = tables[label].drop(AREA)

    pathways = tables["Pathway"]
    dealt = rng.permutation(np.arange(pathways.height) % config.areas)
    tables["Pathway"] = pathways.with_columns(pl.Series(AREA, dealt.tolist()))

    for label in ("Pathway", "Disease", "Site"):
        tables[label] = tables[label].with_columns(
            pl.col(AREA).map_elements(lambda g: AREAS[int(g)], return_dtype=pl.String).alias("therapeutic_area")
        )

    tables["Gene"] = tables["Gene"].with_columns(pl.Series("symbol", gene_symbols(rng, tables["Gene"].height)))
    tables["Pathway"] = tables["Pathway"].with_columns(
        pl.Series("name", pathway_names(rng, tables["Pathway"].height))
    )
    tables["Disease"] = tables["Disease"].with_columns(
        pl.Series("name", disease_names(rng, tables["Disease"]["therapeutic_area"].to_list()))
    )
    tables["Compound"] = tables["Compound"].with_columns(
        pl.Series("name", [f"GFX-{i:06d}" for i in rng.permutation(tables["Compound"].height * 3)[: tables["Compound"].height]])
    )
    tables["Site"] = tables["Site"].with_columns(
        (pl.col("name") + pl.lit(" ") + pl.Series(rng.choice(
            ["University Hospital", "Medical Center", "Clinical Research Unit", "Cancer Institute", "General Hospital"],
            size=tables["Site"].height,
        ))).alias("name")
    )
    return tables


def concepts(
    tables: dict[str, pl.DataFrame], config: PharmaConfig
) -> tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame]]:
    """The taxonomies as nodes: therapeutic areas and protein classes.

    Deterministic, with no draws, so adding them moved nothing else in a
    seeded run. A disease's area and a gene's protein class are attributes
    as well as edges: the attribute is for a table, the edge is for a graph
    algorithm and for the ontology export.
    """
    areas = pl.DataFrame({ID: [f"ta_{g}" for g in range(config.areas)], "name": AREAS[: config.areas]})
    names = list(PROTEIN_CLASS_TREE)
    classes = pl.DataFrame(
        {
            ID: [f"pc_{n}" for n in names],
            "name": names,
            "level": [1 if PROTEIN_CLASS_TREE[n] is None else 2 for n in names],
        }
    )
    area_id = {name: f"ta_{g}" for g, name in enumerate(AREAS[: config.areas])}
    disease = tables["Disease"]
    gene = tables["Gene"]
    edges = {
        "IN_AREA": pl.DataFrame(
            {SOURCE: disease[ID], TARGET: disease["therapeutic_area"].replace_strict(area_id)}
        ),
        "HAS_PROTEIN_CLASS": pl.DataFrame({SOURCE: gene[ID], TARGET: "pc_" + gene["protein_class"]}),
        "IS_A": pl.DataFrame(
            {
                SOURCE: [f"pc_{c}" for c, parent in PROTEIN_CLASS_TREE.items() if parent],
                TARGET: [f"pc_{parent}" for parent in PROTEIN_CLASS_TREE.values() if parent],
            }
        ),
    }
    return {"TherapeuticArea": areas, "ProteinClass": classes}, edges


def gene_symbols(rng: np.random.Generator, n: int) -> list[str]:
    """HGNC-looking symbols, unique: three or four letters and a number."""
    letters = np.array(list("ABCDEFGHIKLMNPRSTVWZ"))
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < n:
        k = int(rng.choice([3, 4], p=[0.45, 0.55]))
        stem = "".join(rng.choice(letters, size=k))
        symbol = stem + (str(int(rng.integers(1, 20))) if rng.random() < 0.7 else "")
        if symbol not in seen:
            seen.add(symbol)
            out.append(symbol)
    return out


def pathway_names(rng: np.random.Generator, n: int) -> list[str]:
    kinds, subjects = PATHWAY_WORDS
    seen: dict[str, int] = {}
    out = []
    for _ in range(n):
        name = f"{rng.choice(subjects)} {rng.choice(kinds)}"
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name} {seen[name]}")
    return out


def disease_names(rng: np.random.Generator, areas: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for area in areas:
        nouns, qualifiers = DISEASE_WORDS[area]
        name = f"{rng.choice(qualifiers)} {rng.choice(nouns)}"
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name} type {seen[name]}")
    return out
