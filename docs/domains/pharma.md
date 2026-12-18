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
| TherapeuticArea | name: the top of the disease classification |
| ProteinClass | name, level: a two-level protein classification after ChEMBL's (kinase is an enzyme, GPCR a membrane receptor) |

| relationship | between | attributes |
|---|---|---|
| `PARTICIPATES_IN` | Gene to Pathway | `is_primary` |
| `INTERACTS_WITH` | Gene to Gene (undirected, stored once) | `confidence`, `method` |
| `SUBCLASS_OF` | Disease to Disease | |
| `IN_AREA` | Disease to TherapeuticArea | |
| `HAS_PROTEIN_CLASS` | Gene to ProteinClass | |
| `IS_A` | ProteinClass to ProteinClass | |
| `ASSOCIATED_WITH` | Gene to Disease | `evidence_id`, `score`, `source_type`, `evidence_count`, `first_reported` |
| `TARGETS` | Compound to Gene | `pchembl`, `action`, `is_primary` |
| `DEVELOPS` | Sponsor to Compound | |
| `TESTS`, `STUDIES`, `RUN_AT`, `SPONSORED_BY` | Trial to Compound, Disease, Site, Sponsor | |
| `TREATS` | Compound to Disease | `approved` (year) |
| `MENTIONS_GENE`, `MENTIONS_DISEASE` | Publication to Gene, Disease | |

The taxonomies are nodes as well as attributes: the attribute is for a table, the edge is for a graph algorithm. At `--scale 1.0` there are 20,000 genes, 1,500 pathways, 8,000 diseases, 100,000 compounds, about 4,500 trials and 880,000 publications, and about 2.3M relationships. It generates in about 9 seconds on a laptop. The default `0.02` is a 400-gene graph that is good for demos and tests.

**No attribute on any node or edge says what was planted.** There is no `is_driver` on a gene and no `causal` flag on an association.

## The ontology

Every label, relationship, attribute and allowed value above is declared in an ontology, [graphfaker/domains/pharma/ontology.py](https://github.com/graphgeeks-lab/graphfaker/blob/main/graphfaker/domains/pharma/ontology.py), and every generated graph is checked against it.

**Classes** sit under a small upper level modelled on Biolink's:

```
NamedThing
├── BiologicalEntity
│   ├── Gene                      biolink:Gene              (HGNC)
│   ├── Pathway                   biolink:Pathway           (Reactome)
│   └── DiseaseOrPhenotype
│       └── Disease               biolink:Disease           (MONDO)
├── ChemicalEntity
│   └── Compound                  ~biolink:MolecularEntity  (ChEMBL)
├── Study
│   └── Trial                     ~schema:MedicalTrial      (ClinicalTrials.gov)
├── Organization
│   ├── Site                      ~schema:MedicalOrganization (ROR)
│   └── Sponsor                   ~schema:Organization      (ROR)
├── InformationContentEntity
│   └── Publication               biolink:Publication       (PubMed)
└── Concept
    ├── TherapeuticArea
    └── ProteinClass
```

`~` marks a close match rather than an exact one, and the bracket is where real data of that class gets its identifiers. That is a note for whoever maps real data in, not an identifier: nothing generated carries a real HGNC or MONDO id. Treat the alignments as intended, not certified, and check them against the Biolink release you integrate with.

**Relationships** declare a domain, a range and a cardinality, and where it applies, symmetry (`INTERACTS_WITH` is stored once per pair), transitivity, acyclicity and a minimum count (every gene has exactly one protein class, every compound a developer). `SUBCLASS_OF`, `IN_AREA` and `IS_A` mean `rdfs:subClassOf`. They have different names in the property graph only because each relationship type joins one pair of labels.

**Attributes** declare a datatype, whether they may be null, a unit, and their allowed values or range. The enumerations are the generator's own constants, so the ontology and the data cannot drift apart.

**The check** (`check_ontology(run)`, or `graphfaker ontology pharma --check DIR`) works like a SHACL shapes graph for the property graph. It checks labels, columns, datatypes, enums, ranges, nulls, id prefixes and uniqueness, endpoints, cardinality, minimum counts, symmetry and cycles. It also checks rules that a shape cannot state: a subtype is in its parent's area, an approved compound reached phase 4, every compound has exactly one primary target, a trial's sponsor developed its compound, and only finished trials have outcomes. A generated graph passes 261 checks.

**The export** is OWL 2 in Turtle. `graphfaker generate pharma` writes `ontology.ttl` next to the data, with that run's diseases, therapeutic areas and protein classes written as OWL classes in their hierarchy, so the generated taxonomy opens in Protégé or loads into Neo4j with neosemantics.

```bash
graphfaker ontology pharma --out pharma.ttl            # the schema ontology alone
graphfaker ontology pharma --format json               # the same, as JSON
graphfaker ontology pharma --check ./kg                # validate a dataset; exit 1 on a violation
```

IRIs are minted under `urn:graphfaker:pharma:`, a URN, so the export claims no web domain.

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
| `links` | candidate link | the ground truth for link prediction: `relation` (`ASSOCIATED_WITH` or `TREATS`), `source`, `target`, `label`, and `kind` (`hidden_driver`, `hidden_modifier`, `repurposing`, `random_negative`, `hard_negative`) |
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
| `grow` | `everything` | what `scale` adds above 1.0: `everything`, or `evidence` about the same genes and diseases |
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

## Larger graphs

At 1.0 the graph already has about as many genes as people do, so a larger `scale` adds genes that could not exist. What is far from its real size is the evidence:

| | `scale=1.0` | real, as of December 2026 |
|---|---:|---|
| genes | 20,000 | 20,577 human protein-coding genes (NCBI Gene) |
| pathways | 1,500 | 2,889 human pathways (Reactome) |
| diseases | 8,000 | 23,214 human diseases (Mondo) |
| compounds | 100,000 | 2,921,148 (ChEMBL 37) |
| trials | 4,517 | 616,730 studies (ClinicalTrials.gov) |
| publications | 878,245 | 41.6M records (PubMed) |

`--grow evidence` stops genes, pathways and diseases at their size at 1.0, and lets `scale` add papers, compounds, trials, sites and sponsors. With the same seed, the genes, diseases, mechanisms and hidden associations are the same at 1.0, 3 and 10, so a method can be compared on the same truth with more evidence. Up to 1.0 it changes nothing.

```bash
graphfaker generate pharma --scale 10 --grow evidence --seed 1 --out ./kg
```

Measured at `medium`, seed 1 (AUC on hidden gene-disease links):

| | 0.1 | 1.0 | 10, everything | 10, evidence |
|---|---:|---:|---:|---:|
| relationships | 0.2M | 2.3M | 22.8M | 21.2M |
| genes | 2,000 | 20,000 | 200,000 | 20,000 |
| true associations hidden | 53% | 55% | 55% | 55% |
| observed associations that are causal | 61% | 60% | 60% | 60% |
| `gene_popularity` | 0.61 | 0.63 | 0.64 | 0.63 |
| `shared_pathways` | 0.67 | 0.67 | 0.68 | 0.67 |
| `co_mentions` | 0.63 | 0.63 | 0.63 | 0.65 |
| co-mentioned, unassociated pairs that are true | 9% | 10% | 9% | 2% |
| hidden repurposing links | 1,049 | 13,090 | 1,020,964 | 119,398 |

Gene-disease link prediction is about equally hard at every size. Two things are not constant. With `grow="evidence"`, more papers mean more accidental co-mentions, so a single co-mention is worth less. And repurposing links grow faster than the graph under `everything`: a driver gene is inherited by more subtypes as the disease tree grows, and one popular target can account for a quarter or more of the positives. They are not independent, so judge a repurposing score per target, and do not compare it across sizes.

Repurposing is also easy at every size: about nine in ten of its positives are diseases the compound's target is already associated with, and looking that up scores 0.81 to 0.92.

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

## The graph as it arrives: `pharma-sources`

The graph above is the clean one: one node per gene, one name per disease, every field
filled. A real R&D graph is assembled from many sources. AbbVie's ARCH harmonises over 200,
and each one names the same gene, disease, compound or company its own way. `pharma-sources`
keeps the clean graph as the hidden truth and projects it through seven sources, loaded side
by side and unresolved, the way a demo meets production:

```bash
graphfaker generate pharma-sources --scale 0.02 --mess medium --seed 42 --out ./kg-sources
```

| source | holds | how it names things |
|---|---|---|
| `gene_registry` | every gene | current symbol, with previous and alias symbols listed (HGNC-like authority) |
| `genome_db` | genes, interactions, pathway membership | an older snapshot: renamed genes often under the old symbol (Ensembl-like) |
| `disease_ontology` | every disease, the hierarchy | name, with synonyms listed (MONDO-like) |
| `literature_miner` | associations, paper mentions | **one node per string**: a gene written three ways is three nodes, and an alias two genes share is one |
| `chem_db` | compounds and targets | INN from phase 3, a code name before (ChEMBL-like) |
| `pipeline_tracker` | clinical compounds, developers, approvals | today's company names, vendor-written |
| `trial_registry` | trials, with compound, condition, sponsor and sites | free text, in the trial's own year, so a renamed sponsor appears under its old name |

Every record carries `asserted_by` and its `source_key`. Pathways, publications, protein
classes, therapeutic areas and trials stay single reference nodes.

Each source numbers its own keys, so `GR:12` in the registry and `GDB0000012` in the genome
snapshot are unrelated, as they would be in two real databases. Record ids, row order
and the order of edges are shuffled as well, so none of them says which entity a record is. A test holds both: resolving by
key numbers, ids or row positions alone does no better than chance.

**What is planted** (`--mess low | medium | high`): renamed genes, alias symbols, aliases
that collide with another gene's symbol, disease synonyms, inverted names and abbreviations,
compound code-name formats and INNs, company and site name variants, renamed sponsors,
missing values, conflicting values and rare typos.

These are declared failure modes, not a measured error model. Synthetic corruption is known
to be far easier than real error, so use this to find out *whether* an app, a pipeline or an
agent copes with each kind of mess, not to predict its accuracy in production.

**The ground truth** (`truth/`):
- `crosswalk`: every record, the entity it stands for, how it was written and in which form;
  an ambiguous record has a row per entity;
- `conflicts`: every wrong value, with the true one;
- `entities`;
- `canonical_edges`: the clean graph's edges, to score what a resolution recovers;
- `links`: the pack's link-prediction key.

**Scoring a resolution.** `evaluate_resolution(run, clusters)` takes `record_id -> cluster`
and reports two things:
- per label: pairwise precision, recall and F1, entities split and false merges;
- the share of the clean graph's compound → target → disease paths the resolved graph
  contains. The two edges come from different sources, so this is the cross-source question
  a demo on clean data answers and an unresolved graph doesn't.

`resolution_report(run)` runs four baselines that use only what the sources show: `none`
(sources side by side), `exact` name, `normalized` name, and `dictionary` (normalized plus
the registry's aliases and the ontology's synonyms). At `--scale 0.02`, seed 42:

| baseline | gene F1 | disease F1 | compound F1 | paths recovered (medium) | false paths (medium) | paths recovered (high) | false paths (high) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0 | 0 | 0 | **0%** | 0 | **0%** | 0 |
| `exact` | 0.64 | 0.31 | 0.74 | 69% | 1 | 60% | 344 |
| `normalized` | 0.64 | 0.76 | 0.94 | 69% | 1 | 60% | 344 |
| `dictionary` | 0.94 | 0.86 | 0.94 | 99% | 413 | 97% | 924 |
| a perfect resolution | 1 | 1 | 1 | 100% | 1 | 98% | 438 |

F1 is at `medium`. What it shows:

- **Loading sources side by side answers no cross-source question.** Without resolution
  there is no path from a compound to a disease through its target.
- **Name normalisation fixes companies and sites, not genes.**
  - Gene records differ by symbol history and aliases, not by spelling.
  - The normaliser knows the site abbreviations this generator uses, so site F1 at 1.0 is
    its ceiling, not a finding.
- **A dictionary recovers almost every path, and invents hundreds.** Which gene a colliding
  alias lands on depends on which the lookup reads first, so the false paths move with the
  registry's row order and with which aliases the miner wrote (406, 821 and 924 at `high` in
  three versions of this generator). The count is a property of a first-come lookup, not a fixed number.
  - Aliases that collide with another gene's symbol merge two genes.
  - Every path through the merged node is then claimed for both.
  - This is the trade-off a curated lookup makes, and an agent querying the graph can't see
    it.
- **Some mess no resolver can undo.**
  - When the literature miner writes two genes as one string, its node stands for both. Even
    a perfect resolution loses about 2% of paths at `high` and claims false ones.
  - A compound's INN and its code name share no characters. 20 compounds stay split under
    every name-based baseline, and only a crosswalk or the structure can join them.

## What it is not

It is a model of how an R&D knowledge graph comes to look the way it does, not a model of human biology. Gene symbols, disease names and pathway names are generated labels: a name says nothing about the mechanism, and none of them refers to a real gene or disease. Relative magnitudes (degree tails, study bias, the genetic-support effect on trial success) follow published patterns. Absolute numbers are not calibrated against any real knowledge graph.
