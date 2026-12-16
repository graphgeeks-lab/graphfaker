# AMLworld without its last days: a robustness check

Written 15 December 2026, before the runs. **Post-hoc:** it was prompted by looking at the data
after the round 2 results were known. It does not replace the registered round 2 result, which
stays on the full files, and it is not a new time window for LI-Small.

**Why.** From 11 September 2022 the AMLworld files hold very few transactions, and 55 to 75% of them
are laundering. Every account active from that date is labelled positive: 716 accounts (11% of
positives) in HI-Small and 164 (3%) in LI-Small. `edge_gnn` and `edge_gnn_ports` read each
transaction's date; the other seven arms do not.

**What changes.** Transactions from 11 September on are removed (`--limit-rows`, which keeps the
earliest rows). Nothing else does: same sealed predictions, nine arms, five seeds, code, settings.

| file | transactions kept | removed | laundering kept |
|---|---|---|---|
| HI-Small | 5,077,237 | 1,108 | 4,522 of 5,177 |
| LI-Small | 6,923,826 | 223 | 3,431 of 3,565 |

Accounts that were positive only through a removed transaction become negative or drop out, so the
splits change and scores can move for every arm. The seven arms that never see dates show how
much of any movement comes from that.

**What we will report, whatever it shows.**

1. AUC and cost per arm, before and after, and each edge GNN's lead over `gin` and `mlp_nbr`.
2. Every pair whose paired verdict changes.
3. The net scores of the worlds and the rivals on the trimmed files.

**How we will read it.** If either edge GNN stops beating `gin` or `mlp_nbr` on all five seeds, its
lead depended on the last days and the paper must say so. If both still win every seed, the
ranking stands, and any shrinkage of the lead is reported as a number.

## Results

Added 16 December 2026, after all ten runs finished. Everything above this line was written before them.

**Both edge GNNs still beat `gin` and `mlp_nbr` on all five seeds, on both files and both metrics, so
by the rule above the ranking stands.** The lead on cost shrinks by 11 to 18% on HI-Small. On
LI-Small the changes are small and go both ways.

Means over five seeds, full file → trimmed file. Cost is the share of the cost of raising no alerts.

| arm | HI-Small AUC | HI-Small cost | LI-Small AUC | LI-Small cost |
|---|---|---|---|---|
| logistic | 0.535 → 0.539 | 1.001 → 1.001 | 0.555 → 0.552 | 1.005 → 1.008 |
| mlp | 0.534 → 0.542 | 1.006 → 1.001 | 0.556 → 0.552 | 1.008 → 1.009 |
| logistic_nbr | 0.785 → 0.789 | 0.934 → 0.952 | 0.786 → 0.783 | 0.963 → 0.967 |
| mlp_nbr | 0.822 → 0.821 | 0.898 → 0.921 | 0.826 → 0.824 | 0.947 → 0.942 |
| graphsage | 0.687 → 0.690 | 0.990 → 0.994 | 0.695 → 0.677 | 0.996 → 0.997 |
| gin | 0.797 → 0.790 | 0.922 → 0.936 | 0.813 → 0.808 | 0.974 → 0.978 |
| gat | 0.718 → 0.724 | 0.982 → 0.981 | 0.713 → 0.713 | 0.996 → 1.001 |
| edge_gnn | 0.899 → 0.894 | 0.688 → 0.735 | 0.885 → 0.880 | 0.869 → 0.859 |
| edge_gnn_ports | 0.900 → 0.895 | 0.677 → 0.737 | 0.888 → 0.889 | 0.851 → 0.863 |

Lead of each edge GNN:

| lead | HI-Small AUC | HI-Small cost | LI-Small AUC | LI-Small cost |
|---|---|---|---|---|
| edge_gnn over gin | 0.102 → 0.104 | 0.234 → 0.201 | 0.073 → 0.072 | 0.105 → 0.119 |
| edge_gnn over mlp_nbr | 0.076 → 0.073 | 0.210 → 0.186 | 0.060 → 0.057 | 0.078 → 0.083 |
| edge_gnn_ports over gin | 0.103 → 0.105 | 0.244 → 0.199 | 0.076 → 0.081 | 0.124 → 0.115 |
| edge_gnn_ports over mlp_nbr | 0.078 → 0.074 | 0.221 → 0.184 | 0.063 → 0.065 | 0.096 → 0.080 |

Paired verdicts that changed. Every change is between a win and a tie; no winner reversed.

| file | metric | pair | full | trimmed |
|---|---|---|---|---|
| HI-Small | cost | edge_gnn, edge_gnn_ports | edge_gnn_ports | tie |
| HI-Small | cost | gat, mlp | gat | tie |
| HI-Small | cost | logistic_nbr, mlp_nbr | mlp_nbr | tie |
| LI-Small | AUC | edge_gnn, edge_gnn_ports | tie | edge_gnn_ports |
| LI-Small | AUC | gat, graphsage | tie | gat |
| LI-Small | AUC | gin, mlp_nbr | tie | mlp_nbr |
| LI-Small | cost | gat, logistic | tie | gat |
| LI-Small | cost | gin, graphsage | tie | gin |
| LI-Small | cost | gin, logistic_nbr | tie | logistic_nbr |
| LI-Small | cost | gin, mlp_nbr | tie | mlp_nbr |
| LI-Small | cost | graphsage, logistic | tie | graphsage |
| LI-Small | cost | logistic, mlp | logistic | tie |
| LI-Small | cost | logistic_nbr, mlp_nbr | tie | mlp_nbr |

Net score at the matched world (`high` in every case), AUC / cost:

| predictor | HI-Small full | HI-Small trimmed | LI-Small full | LI-Small trimmed |
|---|---|---|---|---|
| graphfaker worlds | 16 / 15 | 16 / 14 | 17 / 14 | 16 / 15 |
| complexity | 21 / 22 | 21 / 19 | 22 / 16 | 23 / 19 |
| graph_first | 14 / 14 | 14 / 13 | 14 / 12 | 14 / 14 |
| round1_worlds | 8 / 6 | 8 / 6 | 8 / 6 | 8 / 6 |
| literature | 0 / 1 | 0 / 0 | 0 / 0 | 1 / 0 |

The worlds gain one error, `edge_gnn` over `edge_gnn_ports` on LI-Small AUC. The complexity rule gets
that call right. Many changed pairs involve arms that never read dates, so they come from the new
splits rather than the giveaway: close pairs can flip between a win and a tie even when five seeds agree.

Raw files: `tail_check/hi_small.json` and `tail_check/li_small.json` (five seeds merged), the per-seed
files and logs beside them, and `tail_check/compare_*.md`.
