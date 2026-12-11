# Rank agreement, round 2: design

Status: **draft, not yet sealed.** Nothing here is run until this file is committed. Round 1
(docs/rank-agreement.md, Run log) is not edited; round 2 is a separate pre-registration.

## What round 1 left open

Round 1 sealed predictions from GraphFaker worlds and scored them on Elliptic and AMLworld
HI-Small. Two weaknesses decide this design:

1. **At the matched hardness every decided pair was trivial.** All 22 agreements were a
   graph-aware arm beating an own-features arm. Between graph-aware arms the worlds made no
   call (seed ranges overlapped), so round 1 does not show the worlds rank *methods*, only
   method families. A reviewer's prior ("use the graph when own features are weak") does as well.
2. **The worlds have one axis.** Hardness varies how much the graph tells you; own-feature
   signal is near chance (AUC about 0.55) in every world. Elliptic `all` (own AUC 0.85) sat
   outside that range, and that is where the predictions failed.

Round 2 fixes both, and adds rival predictors, so the claim becomes "GraphFaker predicts
rankings between graph methods better than the obvious priors do", or it fails to.

## Changes

### 1. A second world axis: own-feature signal

New fraud dial `attribute_blend` in `HardnessProfile` (0 = pattern accounts carry a risk
profile in their own attributes; 1 = attributes drawn from the legitimate distribution, today's
behaviour). It acts on the account's own columns only: account age (`opened_at`, younger),
`account_type` and `status` mix, `balance`. It is orthogonal to the existing dials, so worlds
form a grid:

| | graph hardness low | medium | high |
|---|---|---|---|
| own signal none (blend 1.0) | round-1 world | round-1 world | round-1 world |
| own signal mid | new | new | new |
| own signal strong | new | new | new |

The mid and strong levels are fixed by calibration on GraphFaker only, targeting own-feature
AUC of about 0.70 and 0.85 at 100,000 accounts. 0.85 is chosen because Elliptic sits there;
that is the point of the axis and is stated, not hidden.

**Calibrated** (`benchmarks/rank_agreement/blend_calibration_s001.json`, 100,000 accounts,
three hardness levels, seeds 1 and 2; own = best single own-feature AUC, the matching measure):

| attribute_blend | 1.0 | 0.8 | 0.6 | 0.5 | 0.4 | 0.3 | 0.2 | 0.1 | 0.0 |
|---|---|---|---|---|---|---|---|---|---|
| own, low | 0.55 | 0.59-0.62 | 0.68-0.70 | 0.73 | 0.78 | 0.82 | 0.87 | 0.91-0.92 | 0.96 |
| own, medium | 0.55 | 0.59-0.61 | 0.68 | 0.73 | 0.76-0.78 | 0.82-0.83 | 0.87 | 0.91-0.92 | 0.96 |
| own, high | 0.55 | 0.57-0.58 | 0.64-0.65 | 0.69-0.71 | 0.74-0.77 | 0.80-0.82 | 0.86-0.88 | 0.91 | 0.95 |

The levels are **1.0** (none, the round-1 worlds), **0.5** (mid, own about 0.72) and **0.2**
(strong, own about 0.87; Elliptic is 0.85). The neighbourhood profile does not move between 1.0
and 0.2 at any hardness, so the two axes are independent over the range used; only at 0.1 and
below does it rise, because neighbourhood features average neighbours' attributes.

**What this axis does not explain.** Elliptic `local` and `all` have the same profile (own
0.85, neighbourhood 0.76): the best single feature is a local one in both. Yet the round-1
predictions held on `local` and failed on cost on `all`. So strong own-feature signal is not
what separates them; `all` adds 72 features that already aggregate each transaction's
neighbours, which makes the hand-built neighbourhood features redundant. The matching profile
needs a third coordinate that sees this, for example how much the neighbourhood features add
over own features (logistic on own plus neighbourhood, minus logistic on own). Decide before
sealing: add it to the profile, or report `all` as a case the worlds are not built to cover.

This also serves the product: "own features weak, graph informative" and "rich KYC features"
are both real deployments, and a demo bank should be able to be either.

### 2. More graph-aware arms

Round 1 had two GNNs. Round 2 has five, plus the two neighbourhood-feature arms, so 21 of 36
pairs are between graph-aware arms.

| arm | what it is | why |
|---|---|---|
| logistic, mlp | own features | as round 1 |
| logistic_nbr, mlp_nbr | hand-built neighbourhood features | as round 1 |
| graphsage | DirSAGE, mean aggregation | as round 1 |
| gin | directional GIN, no edge attributes | sum aggregation without edge features |
| gat | directional GATv2 | attention; a common default |
| edge_gnn | DirGINE, sum plus LayerNorm (round-1 calibration) | as round 1 |
| edge_gnn_ego | edge_gnn plus ego IDs and port numbering | the AMLworld literature's strongest family (Egressy et al., Multi-GNN) |

All share hidden 64, 80 epochs, threshold chosen on validation, miss cost 20. GAT on five
million edges needs a memory probe on a GraphFaker world first, as for round 1.

### 3. Five seeds and a paired decision rule

Round 1 decided a pair when min-max seed ranges did not overlap. With more seeds that rule
gets stricter, not sharper. Round 2: a pair is decided when **all five seeds favour the same
arm, paired by seed** (same world or split, same initialisation seed). One-sided chance of
that under no difference is 1/32. The same rule applies to predictions and observations.

### 4. Rival predictors, scored the same way

Each makes its own pairwise calls, sealed with GraphFaker's:

- **graph-first**: any graph-aware arm beats any own-feature arm; no other call.
- **complexity**: edge_gnn_ego > edge_gnn > gat > gin > graphsage > mlp_nbr > logistic_nbr >
  mlp > logistic.
- **literature**: orders reported in published work, only where a paper covers the dataset
  (AMLworld: Egressy et al.; Elliptic: Weber et al.). Written down before observation.
- **round-1 worlds**: the round-1 predictions at the matched hardness, for continuity.

**Primary score: net correct calls** = agreements minus disagreements, over all 36 pairs and
both metrics. Abstaining scores zero, so a predictor cannot win by abstaining or by guessing.
Also reported: agreements, disagreements, decided count, and the same restricted to the 21
graph-vs-graph pairs (the **secondary score, and the one the claim rests on**).

### 5. Matching a dataset to a world

Round 1 matched on the neighbourhood profile only. Round 2 matches on both axes: the world
cell nearest in (own-feature AUC, neighbourhood AUC) to the dataset's, both measured on the
training split with the fixed baseline arms. All cells are reported; the matched one is
primary.

### 6. Datasets

| dataset | real? | edge attributes | status |
|---|---|---|---|
| Elliptic, own features | real | no | observed in round 1 for 6 arms |
| Elliptic, all features | real | no | observed in round 1; the case the new axis must cover |
| AMLworld HI-Small | simulated | yes | observed in round 1 |
| AMLworld **LI-Small** | simulated | yes | **unseen**; the held-out case |
| DGraph-Fin | real | edge type, time | candidate; check licence, registration and size first |

Edge-attribute arms are not run on Elliptic (no edge attributes); their pairs there are
"no prediction". Reusing round-1 datasets is stated: round 2's new evidence is the new arms,
the new axis, the rivals, and the unseen datasets.

## Steps and calendar

| when | step | GraphFaker only? |
|---|---|---|
| before anything | commit the round-1 HI-Small results and this design | |
| week of 14 Dec | `attribute_blend` dial, tests, docs; gin, gat, edge_gnn_ego arms; paired rule; rivals in `agreement.py` | yes |
| week of 14 Dec | calibrate the dial levels and edge_gnn_ego; memory probe for gat at HI-Small size | yes |
| week of 21 Dec | sealed predict: 9 cells x 5 seeds at 100,000 accounts (about 10 to 12 hours) plus sealed rival calls; commit | yes |
| week of 28 Dec | observe Elliptic (2), HI-Small, LI-Small, DGraph-Fin if cleared; compare; commit | no |
| January | write; figures; freeze 24 Jan; submit by 31 Jan | |

## What would count as a result

- **Strong:** at the matched cell GraphFaker has a higher net score than every rival on the
  graph-vs-graph pairs, on the real datasets as well as AMLworld.
- **Useful:** it beats graph-first and complexity but not the literature where literature
  exists. Then the claim is "GraphFaker reaches the literature's ranking without the
  literature", which matters for new domains (pharma) where there is none.
- **Negative, still publishable:** it does no better than the rivals. Round 1's family-level
  agreement then stands as the finding, with this as its limit.

## Open questions for review

- DGraph-Fin's terms: research use, registration, whether results may be published.
- Whether edge_gnn_ego fits in memory at HI-Small size (ego IDs add little; port numbering
  needs sorted edge lists per node).
- Whether to also seal predictions at 500,000 accounts, to check world size does not change
  the ranking.
