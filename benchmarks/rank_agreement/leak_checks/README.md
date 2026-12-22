# Leak checks for the rank-agreement study

Two traces that only planted data carried were found in the round-2 worlds after the study, and fixed in GraphFaker
1.8.0. These checks rerun the affected worlds with each trace removed and rescore them against the sealed round-2
predictions (`../predictions_r2.json`, untouched). They are post-hoc: each reading rule below was written before its
reruns. They back Sections VII-E and VII-F of the paper.

```bash
python benchmarks/rank_agreement/leak_checks/score.py     # rescoring only; any recent graphfaker
```

The reruns themselves need **GraphFaker 1.7.0** (`git checkout 51d394d`), the version that made the sealed worlds;
later versions make different banks. Each `run.py` names its command in its docstring.

## 1. Opening dates (`opening_dates/`)

**The trace.** In the low and medium worlds some mule accounts are opened during the simulated period, and no
ordinary account is. `opened_at` is an input to every detector. It gives away 45 to 62 of 826 to 899 fraud accounts
in the low worlds (5 to 7%) and 11 to 22 of 488 to 525 in the medium ones (2 to 4%). The high worlds have none, so
the registered (matched-world) scores cannot change.

**The rerun.** Each account opened during the period gets the opening date of a randomly chosen ordinary account.
Same worlds, splits, nine detectors, five seeds, training and thresholds; 30 worlds in all.

**Reading rule.** The paper claims that on both AMLworld files the low and medium worlds beat the complexity ordering
(43 and 38). If either unblended world falls to or below it on either file, the claim depended on the leak.

**Result: the claim stands.** Net score (AUC + cost), sealed → corrected:

| | low | low 0.5 | low 0.2 | medium | medium 0.5 | medium 0.2 | complexity |
|---|---|---|---|---|---|---|---|
| Elliptic, local | 19 → 19 | 25 → 22 | 24 → 19 | 19 → 18 | 25 → 28 | 23 → 26 | 32 |
| Elliptic, all | 3 → 5 | 7 → 7 | 7 → 5 | 4 → 4 | 10 → 12 | 8 → 10 | 15 |
| HI-Small | 54 → 54 | 50 → 48 | 49 → 49 | 48 → 47 | 34 → 37 | 36 → 32 | 43 |
| LI-Small | 51 → 52 | 46 → 44 | 43 → 45 | 45 → 45 | 30 → 32 | 33 → 31 | 38 |

Paired calls changed, of 72 per world: 5, 9, 7, 1, 9 and 6; none reversed.

## 2. The recurring flag on lookalike payrolls (`recurring_flag/`)

**The trace.** Every ordinary salary is marked `recurring`, but the salaries of a lookalike payroll (an honest
fan-out) are not. Only `edge_gnn` and `edge_gnn_ports` read the flag. Unlike the opening dates, this is present in the
high worlds, so it could touch the registered scores.

**The rerun.** The unmarked salaries are marked (359 to 395 of about 45,000 per run). Only the two edge models are
rerun, on the two matched worlds (`high`, `high|blend=0.2`); the other seven detectors keep their sealed values.

**Reading rule.** If the corrected matched total reaches the ordering's, or any resolved call then contradicts the
ordering, the main result depended on the flag.

**Result: the main result stands.** Matched net score 93 → 87 against the ordering's 128 (without AMLworld's last
days, 92 → 87 against 129). Six of 144 paired calls changed, all between a win and no call.

**Both corrections together** (`run_low_medium.py`): the unblended low and medium worlds with the opening dates and
the flag both corrected. No paired call changes against the opening-date check. Net scores: low 19, 5, 54 and 52;
medium 18, 4, 47 and 45 (Elliptic local, Elliptic all, HI-Small, LI-Small), against the ordering's 32, 15, 43 and 38.
