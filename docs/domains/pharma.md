# Pharma R&D knowledge graph

An R&D knowledge graph of genes, pathways, diseases, compounds, clinical trials, trial sites, sponsors and the literature, in the shape a pharmaceutical company builds one: linked ontologies, curated associations, a drug pipeline and a long tail of papers. Underneath it, and recorded as ground truth, are **the genes that really drive each disease**. The graph shows only part of that truth, plus noise, plus clusters of literature that look like mechanisms and are not.

```bash
graphfaker generate pharma --scale 0.02 --hardness medium --seed 42 --out ./kg
```

```python
from graphfaker.domains.pharma import generate, baseline_report, evaluate, evidence_report

run = generate(scale=0.02, hardness="medium", seed=42)
print(baseline_report(run))      # what naive link predictors score
print(evidence_report(run))      # which edge attributes tell causal from artefact
```

## Why simple fake data is not enough

A demo knowledge graph made of uniformly random genes, diseases and links looks plausible in a screenshot and falls apart as soon as anyone runs an algorithm on it. There are no hub genes, so centrality ranks nothing. There are no pathways, so community detection finds nothing. There is no reason any link exists, so link prediction has nothing to learn, and nothing to be scored against.

This pack draws the biology first and the knowledge graph second, so the graph has the properties a real one has:

- **Heavy tails.** A few genes interact with many others, sit in many pathways and are written about constantly; most are not.
- **Modules.** Each disease is driven by genes from a few pathways in its therapeutic area, and subtypes inherit part of their parent's mechanism.
- **Study bias.** What gets observed depends on how well studied a gene is, not only on what is true. This is the confounder every real knowledge graph has.
- **Consequences.** Drug programs are aimed at what the graph shows; whether their trials succeed depends on what is true. A program built on a causal driver succeeds in phase 2 about twice as often as one built on noise or hype, which is the industry's own finding.

## What it contains

| node type | attributes |
|---|---|
| Gene | symbol, protein class (kinase, GPCR, ion channel, enzyme, ...), chromosome, length |
| Pathway | name, source (Reactome, KEGG, WikiPathways), therapeutic area |
| Disease | name, prevalence per 100,000, therapeutic area |
| Compound | name, modality, molecular weight, logP, highest phase reached |
| Trial | phase, start year, status, outcome, enrollment |
| Site | name, country, enrollment rate, therapeutic area |
| Sponsor | name, kind (large pharma, biotech, academic, government) |
| Publication | year, journal, citations |

| relationship | between | attributes |
|---|---|---|
| `PARTICIPATES_IN` | Gene to Pathway | `is_primary` |
| `INTERACTS_WITH` | Gene to Gene (undirected, stored once) | `confidence`, `method` |
| `SUBCLASS_OF` | Disease to Disease | |
| `ASSOCIATED_WITH` | Gene to Disease | `evidence_id`, `score`, `source_type`, `evidence_count`, `first_reported` |
| `TARGETS` | Compound to Gene | `pchembl`, `action`, `is_primary` |
| `DEVELOPS` | Sponsor to Compound | |
| `TESTS`, `STUDIES`, `RUN_AT`, `SPONSORED_BY` | Trial to Compound, Disease, Site, Sponsor | |
| `TREATS` | Compound to Disease | `approved` (year) |
| `MENTIONS_GENE`, `MENTIONS_DISEASE` | Publication to Gene, Disease | |

At `--scale 1.0` there are 20,000 genes, 1,500 pathways, 8,000 diseases, 100,000 compounds, about 4,500 trials and 880,000 publications, and about 2.3M relationships. It generates in about 13 seconds on a laptop. The default `0.02` is a 400-gene graph that is good for demos and tests.

**No attribute on any node or edge says what was planted.** There is no `is_driver` on a gene and no `causal` flag on an association.

## How it is generated

1. **Entities**, drawn by the generic engine with a latent *therapeutic area* factor. The area sets disease prevalence, the baseline trial success rate and site enrollment rates.
2. **Structure.** Every gene gets a primary pathway, and hub genes get several. Interactions are weighted toward hubs, and 60% of them fall within the gene's own pathway. Diseases form a forest per area: about one in seven is a root, and subtypes attach preferentially.
3. **Mechanisms (the truth).** Each disease gets a module of one to three of its area's pathways (a subtype usually shares its parent's) and about `genes_per_disease` causal genes from them. Roughly 40% are *drivers* and the rest *modifiers*.
4. **Observation.** Each true pair becomes an `ASSOCIATED_WITH` edge with a probability that rises with the gene's study intensity, raised to `study_bias`. Drivers are more visible than modifiers. *Noise* associations are added on popular genes and common diseases. *Hype mechanisms* are a fashionable pathway's best-studied genes written up against a disease they do not drive, and nearly all of them are observed.
5. **Literature.** Every observed association has `evidence_count` papers co-mentioning its pair. Some hidden associations leave a trace (a paper nobody curated). Reviews mention a disease together with genes from its module pathways, causal or not, and background papers mention popular genes.
6. **Pipeline.** Chemical series are aimed at druggable genes with observed associations. Kinase series are promiscuous. A lead goes to the clinic for one or two diseases its target is observed against. Phase 1 is safety. Phases 2 and 3 succeed at the area's base rate times 1.45 for a driver, 1.0 for a modifier and 0.3 for anything non-causal. Trials still running at `last_year` are `recruiting` with no outcome.

## The ground truth

| frame | one row per | what it holds |
|---|---|---|
| `mechanisms` | mechanism | disease, kind (`causal` or `hype`), `is_causal`, pathways, genes and their `roles`, how many are observed |
| `genes` | gene in a mechanism | `role` (`driver`, `modifier`, `hyped`), `is_causal`, `observed` |
| `evidence` | `ASSOCIATED_WITH` edge from a mechanism | `evidence_id`, mechanism, kind, `is_causal`; noise edges are absent, so an edge not listed is not causal |
| `links` | candidate link | the answer key for link prediction: `relation` (`ASSOCIATED_WITH` or `TREATS`), `source`, `target`, `label`, and `kind` (`hidden_driver`, `hidden_modifier`, `repurposing`, `random_negative`, `hard_negative`) |
| `area` | therapeutic area | the latent parameters |

`hard_negative` gene-disease pairs are genes from the disease's own module pathways that do not drive it: close in the graph and wrong in the biology. Hard repurposing negatives are diseases a compound's target is observed against only through noise or hype.

The sinks find these tables by shape, as they do for every pack. In Neo4j, LadybugDB and DuckDB, a mechanism becomes a `Pattern` node, its genes join it through `IN_PATTERN`, and the evidence labels are copied onto `ASSOCIATED_WITH` edges. Use `--blind` to keep the truth out of the database for an honest benchmark.

## Three tasks it supports

- **Target identification (link prediction).** Rank unobserved gene-disease pairs and score the ranking with `evaluate(run, scores)` against the hidden links. The evaluation reports AUC overall, against random negatives and against hard negatives, plus average precision.
- **Drug repurposing.** Rank compound-disease pairs with `evaluate(run, scores, relation="TREATS")`.
- **Evidence triage (edge classification).** Tell causal associations from noise and hype, against the `evidence` table.

Trial outcomes and site enrollment add two more, with labels already in the graph: predict a trial's outcome from its target's evidence, and pick sites for a new trial.

## What naive predictors get

`baseline_report` scores six heuristics built from the graph alone. Here is the AUC on the hidden gene-disease links at `--scale 0.05`, averaged over two seeds:

| heuristic | low | medium | high |
|---|---|---|---|
| `gene_popularity` (observed association degree) | 0.68 | 0.62 | 0.59 |
| `gene_literature` (papers mentioning the gene) | 0.66 | 0.60 | 0.60 |
| `co_mentions` (papers mentioning both) | 0.74 | 0.63 | 0.57 |
| `shared_pathways` (with the disease's observed genes) | 0.69 | 0.64 | 0.61 |
| `ppi_neighbours` (interactions with them) | 0.55 | 0.53 | 0.53 |
| `ontology_relatives` (associated with a parent, sibling or subtype) | 0.68 | 0.62 | 0.57 |

`shared_pathways` scores about 0.5 against hard negatives by construction. The hard negatives are pathway genes, so telling them apart needs more than pathway membership. Interactions are deliberately sparse (four per gene by default). Raise `--interactions-per-gene` and their signal rises with them.

`evidence_report` measures how well each edge attribute separates causal associations from noise and hype:

| attribute | low | medium | high |
|---|---|---|---|
| `score` | 0.93 | 0.71 | 0.54 |
| `source_type` is genetic | 0.71 | 0.59 | 0.53 |
| `evidence_count` | 0.39 | 0.35 | 0.46 |

`evidence_count` falls below 0.5 because artefacts gather on well-studied genes and attract more papers. That is realistic, and it is a signal in reverse. `evidence_blend` reduces it without removing it.

Phase 2 success falls from 57% at `low` to 33% at `medium` and 26% at `high`. More hype and noise in the graph means more programs aimed at targets that do nothing.

## Options

| option | default | what it changes |
|---|---|---|
| `scale` | 0.02 | sizes; 1.0 is 20,000 genes |
| `hardness` | `medium` | the five dials below, as presets |
| `areas` | 6 | therapeutic areas (up to 8) |
| `genes_per_disease` | 5.0 | average causal genes per disease |
| `interactions_per_gene` | 4.0 | average interaction degree |
| `series_size` | 20 | compounds per chemical series |
| `clinical_rate` | 0.4 | share of series whose lead enters the clinic |
| `first_year`, `last_year` | 1995, 2026 | the literature's span; trials running past `last_year` are still recruiting |

| hardness dial | low | medium | high |
|---|---|---|---|
| `observed_fraction`: true associations shown as edges | 0.75 | 0.55 | 0.40 |
| `study_bias`: how much observation favours studied genes | 0.3 | 0.8 | 1.3 |
| `noise_rate`: spurious associations per observed true one | 0.1 | 0.3 | 0.6 |
| `hype_ratio`: hype mechanisms per disease | 0 | 0.3 | 0.6 |
| `evidence_blend`: how alike causal and artefact evidence looks | 0 | 0.5 | 0.85 |
| `literature_trace`: hidden links with an uncurated paper | 0.5 | 0.25 | 0.1 |

## A query to start with

Candidate genes for each disease: genes that interact with its known genes and share a pathway with them, but are not yet associated with it.

```cypher
MATCH (d:Disease)<-[:ASSOCIATED_WITH]-(known:Gene)-[:INTERACTS_WITH]-(cand:Gene)
      -[:PARTICIPATES_IN]->(:Pathway)<-[:PARTICIPATES_IN]-(known)
WHERE NOT (cand)-[:ASSOCIATED_WITH]->(d)
RETURN d.name AS disease, cand.symbol AS candidate, count(DISTINCT known) AS support
ORDER BY support DESC LIMIT 10
```

Check the answers against `truth/links.parquet`.

## What it is not

It is a model of how an R&D knowledge graph comes to look the way it does, not a model of human biology. Gene symbols, disease names and pathway names are generated labels: a name says nothing about the mechanism, and none of them refers to a real gene or disease. Relative magnitudes (degree tails, study bias, the genetic-support effect on trial success) follow published patterns. Absolute numbers are not calibrated against any real knowledge graph.
