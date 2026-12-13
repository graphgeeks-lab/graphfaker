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

**Tried, 2026-12-11** (scratch measurement on the round-1 datasets and 100,000-account worlds,
seed 1; validation nodes, the same labels the profile already uses):

| | own (logistic) | own + neighbourhood | gain | own explains neighbourhood (R^2, mean) |
|---|---|---|---|---|
| Elliptic `local` | 0.952 | 0.962 | 0.009 | 0.12 |
| Elliptic `all` | 0.944 | 0.957 | 0.013 | 0.17 |
| AMLworld HI-Small | 0.543 | 0.795 | 0.252 | 0.11 |
| worlds, blend 1.0 | 0.57-0.60 | 0.85-1.00 | 0.27-0.41 | 0.23 |
| worlds, blend 0.5 | 0.68-0.74 | 0.84-1.00 | 0.15-0.27 | 0.22 |
| worlds, blend 0.2 | 0.83-0.89 | 0.88-1.00 | 0.04-0.12 | 0.22 |

Neither candidate separates `local` from `all`: the gain is 0.009 against 0.013, and the
label-free R^2 is lower on both than on any world. The difference only shows on the test
period. There, adding the neighbourhood features lifts logistic AUC by 0.027 on `local` and
0.001 on `all`, and `all`'s own features let logistic miss 69 illicit transactions instead of 114.
A profile measured before the test split cannot see that. So `all` is reported as a case the
worlds do not cover, and the reason is stated: the gap opens across Elliptic's time split.

The gain is still worth keeping as a reported coordinate, not a matching one. It shows the
strong-blend worlds (0.04 to 0.12) are the nearest to Elliptic (about 0.01), where round 1's
matched world had 0.28.

**A protocol issue this exposed.** On a fixed split (Elliptic's is by time) the logistic arms
are deterministic, so their three seeds are identical and any non-zero difference counts as
decided. Round 2 needs seed-to-seed variation on fixed-split datasets as on worlds. Proposal:
each seed scores the arms on a bootstrap resample of the test nodes (the same resample for every
arm in that seed), on both worlds and public data.

**Done:** `predict --test-bootstrap` (`test_resample` in the study script). The draw depends only
on the seed, so every arm in a seed is scored on the same nodes, which is what pairing by seed
needs. The flag is written into the sealed protocol and `observe` follows it, so a prediction and
its observations are always scored the same way. Round 2 uses it.

In round 1 one pair was decided by this artefact alone: logistic against logistic with
neighbourhood features on Elliptic, where both arms are deterministic. At the matched hardness
that is two of the 22 agreements on `local`, and one agreement and one of the two cost
disagreements on `all`. On `all` the AUC "agreement" rests on 0.8452 against 0.8460.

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
| gin | DirGIN: the edge GNN's layout (projection, sum, LayerNorm) without edge attributes | against edge_gnn, what edge attributes add |
| gat | DirGAT: two GAT layers per direction, one head, LayerNorm | attention; a common default |
| edge_gnn | DirGINE, sum plus LayerNorm (round-1 calibration) | as round 1 |
| edge_gnn_ports | edge_gnn with port numbers as two extra edge attributes | the AMLworld literature's strongest family (Egressy et al., Multi-GNN) |

All share hidden 64, 80 epochs, threshold chosen on validation, miss cost 20. Edge arms are
skipped where edges have no attributes (Elliptic).

**Ego IDs are left out.** Multi-GNN marks the centre node of each sampled subgraph. Training
here is full-batch, so every node is its own centre and the flag would be a constant. What
carries over is port numbering: each node numbers its distinct partners in order of first
contact (the `days` edge attribute), and each edge carries the source's out-port and the
target's in-port. It lets the model tell five payments from five partners from five payments
from one, which a sum of messages cannot (`port_numbers` in the study script).

**Memory at HI-Small size** (a GraphFaker world of 500,000 accounts and 4.5M transactions, one
seed, 4 threads; no public data):

| arm | peak memory | time |
|---|---|---|
| gin | 4.0 GB | 8 min |
| gat | 11.9 GB | 12 min |
| edge_gnn_ports | 10.5 GB | 15 min |
| graphsage, edge_gnn (round 1) | 10.5 GB together | 4 and 15 min |

GATv2 was the first choice and was killed at 18.5 GB: it builds a hidden-sized vector per edge
to score it, where GAT scores each edge with one number. HI-Small has about 13% more
transactions than the probe, so gat should peak near 13.5 GB with about 15 GB free; if it does
not fit, the fallback is gat at hidden 32, for every dataset alike, decided before sealing.

### 3. Five seeds and a paired decision rule

Round 1 decided a pair when min-max seed ranges did not overlap. With more seeds that rule
gets stricter, not sharper. Round 2: a pair is decided when **all five seeds favour the same
arm, paired by seed** (same world or split, same initialisation seed). One-sided chance of
that under no difference is 1/32. The same rule applies to predictions and observations.

### 4. Rival predictors, scored the same way

Each makes its own pairwise calls, sealed with GraphFaker's:

- **graph-first**: any graph-aware arm beats any own-feature arm; no other call.
- **complexity**: edge_gnn_ports > edge_gnn > gat > gin > graphsage > mlp_nbr > logistic_nbr >
  mlp > logistic.
- **literature**: orders reported in published work, only where a paper covers the dataset
  (AMLworld: Egressy et al.; Elliptic: Weber et al.). Written down before observation.
- **round-1 worlds**: the round-1 predictions at the matched hardness, for continuity.

**Primary score: net correct calls** = agreements minus disagreements, over all 36 pairs and
both metrics. Abstaining scores zero, so a predictor cannot win by abstaining or by guessing.
Also reported: agreements, disagreements, decided count, and the same restricted to the 21
graph-vs-graph pairs (the **secondary score, and the one the claim rests on**).

**Built** (`graphfaker/evaluation/agreement.py`; `predict`, `compare` in the study script):

- `pairwise(..., rule="paired")` decides a pair only when every seed, paired by position, favours
  the same arm; `predict --decision-rule paired` writes the rule into the sealed protocol and
  `compare` applies it to predictions and observations alike.
- `predict --blends 1,0.5,0.2` runs every hardness at every blend; a world is keyed `high` at
  blend 1 (round 1's keys) and `high|blend=0.2` otherwise, and matching picks the nearest cell.
- The rivals are sealed inside the predictions file: graph-first and complexity always;
  `--literature FILE` adds published calls per dataset (`{"elliptic_local": {"any": ["a>b"],
  "sources": [...]}}`, or per metric); `--round1 FILE` adds round 1's sealed calls, used at the
  matched world's hardness. A predictor that says nothing about a pair scores zero on it.
- `compare` prints, per dataset at the matched world, each predictor's agree, disagree and net,
  over all pairs and over graph-vs-graph pairs.

The literature file has to be written, with sources, before predictions are sealed.

Round 2's predict command, once the literature file exists:

```bash
python examples/rank_agreement_study.py predict --scale 0.01 --hardness low,medium,high \
    --blends 1,0.5,0.2 --seeds 1,2,3,4,5 --patterns-per-20k 2 \
    --arms logistic,mlp,logistic_nbr,mlp_nbr,graphsage,gin,gat,edge_gnn,edge_gnn_ports \
    --test-bootstrap --decision-rule paired --jobs 3 --threads 4 \
    --calibration benchmarks/rank_agreement/calibration_s0002.json \
    --round1 benchmarks/rank_agreement/predictions_s001.json \
    --literature benchmarks/rank_agreement/literature_r2.json \
    --out benchmarks/rank_agreement/predictions_r2.json
```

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
| week of 14 Dec | `attribute_blend` dial, tests, docs; gin, gat, edge_gnn_ports arms; paired rule; rivals in `agreement.py` | yes |
| week of 14 Dec | calibrate the dial levels; memory probe for gat at HI-Small size | yes |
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
- Whether to also seal predictions at 500,000 accounts, to check world size does not change
  the ranking.

## Run log

Decisions are recorded here, and committed, before the run they govern.

- **2026-12-12, predictions sealed.** `predictions_r2.json` (sha `666ff61c…`), run from `c480b11`,
  pushed at 15:33:24 UTC in `905b548`.
- **2026-12-12, Elliptic observed** (own and all features, seeds 1-5), after the push.
- **2026-12-12, HI-Small observed** on the full file, seeds 1-5 (3 h 49 min, peak 12.1 GB).
- **2026-12-12, LI-Small window, decided before any LI-Small observation.** LI-Small has
  6,924,049 transactions, 36% more than HI-Small, and gat may not fit in memory. It runs on the
  full file, seeds 1-5. If, and only if, that run fails for memory, it is rerun once on the
  earliest 5,078,345 transactions (HI-Small's size, which is known to fit) and reported as a
  time window. No other window is allowed. This replaces the gat-at-hidden-32 fallback for
  LI-Small: a row window touches only LI-Small and keeps gat at the width the predictions used.
- **2026-12-13, LI-Small observed** on the full file, seeds 1-5 (5 h 18 min, peak 16.1 GB). The
  full run fitted, so the 5,078,345-row fallback was not used.

## Round 2 result

Scored at each dataset's matched world (`high|blend=0.2` for both Elliptic variants, `high` for
both AMLworld files), paired rule, five seeds, test resampling. Files: `compare_r2.json`,
`compare_r2.md`.

Net = agree − disagree, summed over the four datasets:

| predictor | AUC: agree / disagree / net | cost: agree / disagree / net | graph–graph, both metrics: agree / disagree / net |
|---|---|---|---|
| graphfaker | 54 / 4 / 50 | 45 / 2 / 43 | 31 / 4 / 27 |
| complexity | 83 / 11 / 72 | 69 / 13 / 56 | 75 / 21 / 54 |
| graph_first | 41 / 0 / 41 | 34 / 2 / 32 | 0 / 0 / 0 |
| round1_worlds | 21 / 0 / 21 | 14 / 2 / 12 | 0 / 0 / 0 |
| literature | 1 / 0 / 1 | 2 / 0 / 2 | 1 / 0 / 1 |

The pre-registered outcome is the negative one: the worlds did not beat the complexity rival
on net score, on any dataset, on either metric (LI-Small graph–graph cost is a tie, 5 to 5).

What holds:

- When the worlds commit they are right 94% of the time (99 of 105), against 86% (152 of 176)
  for the complexity rival; 89% against 78% on graph–graph pairs.
- They beat graph_first, round1_worlds and the literature on every dataset.
- Elliptic: gat's predicted lead held on both feature sets, and the graph-model order matched
  exactly on AUC with own features.

What failed:

- The contested pair, edge_gnn against edge_gnn_ports on AUC, was unresolved on both AMLworld
  files (within 0.003, seeds split), so it scored for no one. On cost edge_gnn_ports won on
  HI-Small, as the literature said; the worlds had made no call.
- gat and graphsage are over-rated by the worlds on AMLworld. In the `high` world gat has AUC
  0.88; on HI-Small 0.72 and on LI-Small 0.71, below both neighbourhood-feature arms. All four
  AMLworld disagreements are gat against those arms.

Observed after the fact, and labelled so: the arms that held on AMLworld (gin, edge_gnn,
edge_gnn_ports) sum neighbour messages; the two that collapsed (gat, graphsage) average them.
A hypothesis to test, not a finding: AMLworld's signal sits in how many partners an account
has, which averaging discards, while in the worlds the signal survives averaging. A round 3
would vary that in the worlds and seal new predictions.
