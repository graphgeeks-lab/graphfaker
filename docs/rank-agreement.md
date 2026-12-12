# Do synthetic worlds rank methods the way real data does?

GraphFaker's case for evaluation is that its worlds keep the truth and plant the hard cases. That only matters if conclusions drawn in them carry over: if an edge-aware GNN beats GraphSAGE on a GraphFaker bank, does it also beat it on public labelled data? `examples/rank_agreement_study.py` tests that, and it is set up so that the answer can be no.

## The protocol

1. **Predict, then seal.** Every arm is run on GraphFaker banks at each hardness and seed. For each pair of arms the study records which one wins, but only when the two arms' seed ranges do not overlap. Where they overlap, it records *no prediction*, because the worlds themselves did not separate them. The file is sealed with a SHA-256 of its content.
2. **Observe.** The same arms run on a public dataset, with the same training, threshold choice and pricing code, imported from `gnn_hardness_study.py` rather than copied. An observation refuses to run without a sealed prediction, takes its protocol (arms, epochs, width, miss cost) from it, and records the prediction's hash.
3. **Compare.** Each pair gets a verdict: *agree*, *disagree*, *unresolved* (the public data did not separate the two either) or *no prediction*. This is done per metric, because AUC and priced cost can disagree, and that disagreement is the paper's point. Kendall's tau between the mean orders is reported as a summary. With four to six arms, one swap moves it a lot, so the pairwise table is the result.

Each dataset is also matched to the nearest hardness level by its single-feature profile: the best AUC any one own feature, and any one neighbourhood feature, reaches alone. The comparison at that level is the headline. The comparisons at the other levels show how much the choice of level matters.

## The arms

Every dataset is put into one shape (`graphfaker.evaluation.tasks.NodeTask`): a directed graph of money endpoints, the nodes' own features, optional edge attributes, labels that may be unknown, and train, validation and test masks.

| arm | sees |
|---|---|
| `logistic`, `mlp` | the node's own features only |
| `logistic_nbr`, `mlp_nbr` | plus the same hand-built neighbourhood features on every dataset: degree, distinct partners, mean and maximum amount in and out, and the neighbours' mean features |
| `graphsage` | own features and the graph, with separate weights for in- and out-edges |
| `edge_gnn` | the same plus edge attributes: GINE with sum aggregation and LayerNorm, as calibrated below; skipped where edges have none |

The `_nbr` arms compare like with like. Elliptic's full feature set already contains neighbourhood aggregates, and GraphFaker's account features do not, so `logistic` means different things on the two. That is why it can be strong on one and at chance on the other.

## Calibration, on GraphFaker only

Before anything is predicted, `calibrate` checks that the shared-format arms reproduce the paper's own heterogeneous arms (`gnn_hardness_study.py`) on the same banks and the same account split. No public data is read, so choosing an architecture here does not touch the pre-registration.

It was needed. As first written, the shared-format edge GNN (two GINE layers per direction, sum aggregation) scored AUC 0.71–0.83 at medium hardness and was near chance at high, the opposite of the paper's finding. The cause is hubs: a merchant node receives 4,400–5,800 payments, against 166 at the 99th percentile, and a sum over thousands of messages is more than the layer can train on. Four variants were compared at 20,000 accounts, seeds 1 and 2, 80 epochs, two patterns per typology per 20,000 accounts (`benchmarks/rank_agreement/calibration_s0002.json`, sealed `d632222e…`):

| arm | medium AUC | medium cost | high AUC | high cost |
|---|---|---|---|---|
| paper GraphSAGE (heterogeneous) | 0.775–0.806 | 0.72–0.98 | 0.687–0.809 | 0.92–0.98 |
| paper edge GNN, no memo (heterogeneous) | 0.831–0.916 | 0.42–0.60 | 0.751–0.973 | 0.87–0.90 |
| shared GraphSAGE | 0.790–0.839 | 0.74–0.85 | 0.824–0.897 | 0.82–0.83 |
| shared edge GNN, sum | 0.749–0.794 | 0.66–0.70 | 0.729–0.907 | 0.95–1.00 |
| shared edge GNN, mean | 0.861–0.939 | 0.52–0.70 | 0.848–0.853 | 0.98–1.00 |
| **shared edge GNN, sum + LayerNorm** | **0.920–0.960** | **0.38–0.50** | 0.830–0.928 | 0.65–1.00 |
| shared edge GNN, mean + LayerNorm | 0.853–0.932 | 0.67–0.71 | 0.807–0.882 | 0.88–0.90 |

Cost is priced cost as a share of raising no alerts at w = 20; ranges are over the two seeds.

The criterion was the paper's own pair order: does the shared edge GNN beat the shared GraphSAGE wherever the paper's edge GNN beats the paper's GraphSAGE? At medium hardness the paper's order resolves on both metrics, and every variant except plain sum reproduces it. At high hardness it resolves on cost only. Sum, mean and mean with LayerNorm all **reverse** it there, and sum with LayerNorm leaves it **unresolved** (its cost range is wide). Sum with LayerNorm is the only variant that reverses the paper nowhere, and it is the strongest at medium. It also keeps what mean aggregation discards: a fan-in is a count, and sum preserves counts while LayerNorm keeps a hub from swamping the layer.

Two things to state beside any result:
- **The high-hardness edge-GNN-versus-GraphSAGE order is not reproduced in the shared format**, only not contradicted. A prediction on that pair will usually be *no prediction*.
- **The shared format helps GraphSAGE at high hardness** (cost 0.82–0.83 against the paper's 0.92–0.98), because merchants and counterparties are nodes it can aggregate over. The two formats are not the same experiment, which is why the predictions are made in the shared one.

## The datasets

| dataset | what it is | what agreement with it shows |
|---|---|---|
| GraphFaker banks | accounts, merchants and counterparties; transfers, card payments and wires; accounts in a laundering pattern are positive; stratified split | the predictions |
| IBM AML (AMLworld), e.g. `HI-Small_Trans.csv` | simulated transactions between accounts; an account is positive if it sent or received any laundering transaction; the only account attribute is its bank; stratified split | agreement with **another generator**, not with reality |
| Elliptic, `--elliptic-features local` | real Bitcoin transactions; illicit positive, licit negative, unknown unlabelled; split by time step (1–26 train, 27–34 validation, 35–49 test); no edge attributes | whether the GNN and neighbourhood arms order the same way on real data, with graph-blind own features as on GraphFaker |
| Elliptic, `--elliptic-features all` | the same with the 72 neighbourhood aggregates | whether the feature-only arms' standing changes the way the explanation above predicts |

Download them from their publishers and pass the paths. GraphFaker reads them and downloads nothing. Both are published on Kaggle: Elliptic as three CSVs (`elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`), and AMLworld as one transactions file per variant. Check each one's terms before you redistribute results that include its data.

Elliptic's labels are heuristic, and models are known to fail after the dark-market shutdown at time step 43. The fixed temporal split includes those steps, as the literature's does.

## Running it

```bash
pip install "graphfaker[pyg]"

python examples/rank_agreement_study.py calibrate --scale 0.002 --hardness medium,high \
    --seeds 1,2 --out calibration.json

python examples/rank_agreement_study.py predict --scale 0.01 --seeds 1,2,3 \
    --patterns-per-20k 2 --calibration calibration.json --out predictions.json

python examples/rank_agreement_study.py observe --predictions predictions.json \
    --dataset elliptic --path ./elliptic --elliptic-features local --out observed_elliptic_local.json
python examples/rank_agreement_study.py observe --predictions predictions.json \
    --dataset elliptic --path ./elliptic --elliptic-features all --out observed_elliptic_all.json
python examples/rank_agreement_study.py observe --predictions predictions.json \
    --dataset ibm_aml --path ./HI-Small_Trans.csv --threads 4 --out observed_ibm_hi_small.json

python examples/rank_agreement_study.py compare --predictions predictions.json \
    --observed observed_*.json --out comparison.json
```

Every step takes `--threads` (default 4). PyTorch's own default uses every core, and on graphs this size the threads get in each other's way: on a 16-core machine, a 5,000-account calibration took 75 s at the default and 10 s on 2 threads, with identical results.

`compare` prints a table per dataset and writes `comparison.json` and `comparison.md`. Commit `predictions.json` before you run any observation: the commit's date together with the seal is the evidence that the predictions came first.

The GNNs train full-batch. Elliptic (about 200,000 nodes) fits on a laptop. HI-Small is about five million transactions and needs a lot of memory. `--limit-rows N` keeps the earliest N transactions, a time window, for a first pass. State it beside any result that uses it.

## Reading the result

- **Agreement on decided pairs** is the claim: of the pairs both the worlds and the data separated, how many went the same way.
- **Disagreements are findings.** Each names a pair, a metric and a hardness. One you can explain (the feature-only arms on Elliptic `all`, say) tells you where synthetic worlds mislead and why.
- **Unresolved pairs are not support.** If the public data does not separate two arms, the prediction was not tested.
- **Prevalence and test positives are printed beside every comparison.** A ranking on 45 test positives is not a ranking on 4,500.

## Run log, first round

Decisions are recorded here, and committed, before the run they govern.

- **2026-12-10, predictions.** `benchmarks/rank_agreement/predictions_s001.json` (sha256
  `cb81abf6...`, embedding calibration `d632222e...`), committed in `ee2db4a` before any
  observation.
- **2026-12-10, Elliptic observed** (own features and all features, seeds 1 to 3). The edge GNN
  is not run on Elliptic (no edge attributes), so its pairs are "no prediction". At the
  matched hardness (high):

  | Elliptic | AUC agree / disagree / unresolved | cost agree / disagree / unresolved |
  |---|---|---|
  | own features (`local`) | 5 / 0 / 1 | 3 / 0 / 1 |
  | all features | 3 / 0 / 3 | 0 / 2 / 2 |

  The two disagreements are logistic regression beating both neighbourhood-feature arms on cost
  with `all` features. Elliptic's own features carry signal (logistic AUC 0.85; every
  GraphFaker world is near 0.55), and its aggregated features already summarise neighbours.
  The worlds vary graph signal but not own-feature signal, so Elliptic `all` sits outside the
  range they cover. Adding that axis is a second round with its own sealed predictions; this
  round is not edited.

  *Correction, 2026-12-11.* The first reason does not hold: Elliptic `local` has the same
  own-feature profile (best single feature 0.85, logistic 0.85) and agreed. What `all` adds is
  the aggregated neighbour features. See the round 2 design. A second correction: on Elliptic the logistic arms
  are deterministic and the split is fixed, so their three seeds are identical and their pair
  (logistic against logistic with neighbourhood features) was "decided" by any difference at
  all. At the matched hardness that is 2 of the 22 agreements and 1 of the 2 cost
  disagreements. Round 2 scores each seed on a resample of the test nodes.
- **2026-12-10, HI-Small decision, made before it is observed.** Run the full file
  (`HI-Small_Trans.csv`, 5,078,345 transactions), seeds 1 to 3. A memory probe on a GraphFaker
  world of similar size (500,000 accounts, 4.49M transactions; no real data) peaked at 10.5 GB.
  If the full run fails for memory, and only then, rerun once with `--limit-rows 2500000` (the
  earliest 2.5M transactions) and report it as a time window. No other window is tried.
- **2026-12-10, HI-Small observed** on the full file as decided (no fallback: peak memory
  11.9 GB, 1 h 21 min). Prevalence 0.0123, 1,272 test positives; profile own 0.54,
  neighbourhood 0.74, inside the range the worlds cover. At the matched hardness (high):
  AUC 8 agree / 0 disagree / 0 unresolved, cost 6 / 0 / 0. Across all three hardness levels and
  both metrics, 60 decided pairs agree and 1 disagrees (GraphSAGE against the neighbourhood
  logistic arm, AUC, low hardness). The edge GNN ranks first on both metrics, as predicted.
  AMLworld is itself simulated, so this is agreement with another generator, not with reality.

  Read together: where the real data looks like the worlds (own features weak, graph
  informative: Elliptic `local`, HI-Small) every decided prediction at the matched hardness
  held, 22 of 22. Where it does not (Elliptic `all`, own-feature AUC 0.85) the cost predictions
  failed. `compare_s001.md` has all three tables.
