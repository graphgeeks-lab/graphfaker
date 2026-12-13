
## elliptic_local  (prevalence 0.09761, 1083 test positives; nearest hardness: high|blend=0.2)

| hardness | metric | agree | disagree | unresolved | no prediction | tau | predicted order | observed order |
|---|---|---|---|---|---|---|---|---|
| low | auc | 11 | 2 | 4 | 4 | 0.52 | gin > mlp_nbr > graphsage > gat > logistic_nbr > logistic > mlp | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic |
| low | cost_ratio | 10 | 0 | 5 | 6 | 0.52 | gin > mlp_nbr > gat > graphsage > logistic_nbr > logistic > mlp | gat > gin > graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| low|blend=0.5 | auc | 12 | 0 | 4 | 5 | 0.71 | gin > mlp_nbr > gat > graphsage > logistic_nbr > mlp > logistic | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic |
| low|blend=0.5 | cost_ratio | 13 | 0 | 4 | 4 | 0.71 | gin > gat > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| low|blend=0.2 | auc | 11 | 0 | 3 | 7 | 0.62 | gin > mlp_nbr > gat > logistic_nbr > graphsage > mlp > logistic | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic |
| low|blend=0.2 | cost_ratio | 13 | 0 | 4 | 4 | 0.71 | gin > graphsage > gat > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| medium | auc | 9 | 0 | 2 | 10 | 0.81 | gat > gin > graphsage > logistic_nbr > mlp_nbr > logistic > mlp | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic |
| medium | cost_ratio | 10 | 0 | 2 | 9 | 0.81 | gin > gat > logistic_nbr > graphsage > mlp_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| medium|blend=0.5 | auc | 13 | 0 | 3 | 5 | 0.90 | gat > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic |
| medium|blend=0.5 | cost_ratio | 12 | 0 | 4 | 5 | 0.90 | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| medium|blend=0.2 | auc | 11 | 0 | 2 | 8 | 1.00 | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic |
| medium|blend=0.2 | cost_ratio | 12 | 0 | 4 | 5 | 0.81 | gat > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| high | auc | 12 | 0 | 2 | 7 | 1.00 | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic |
| high | cost_ratio | 5 | 0 | 1 | 15 | 0.43 | mlp_nbr > gin > gat > graphsage > logistic_nbr > logistic > mlp | gat > gin > graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| high|blend=0.5 | auc | 13 | 0 | 3 | 5 | 1.00 | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic |
| high|blend=0.5 | cost_ratio | 12 | 0 | 3 | 6 | 0.81 | gat > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| high|blend=0.2 * | auc | 10 | 0 | 3 | 8 | 1.00 | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic |
| high|blend=0.2 * | cost_ratio | 12 | 0 | 3 | 6 | 0.81 | gat > graphsage > gin > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > mlp_nbr > mlp > logistic |

Predictors at the matched world (high|blend=0.2); net = agree - disagree, abstaining scores 0.

| predictor | metric | all: agree / disagree / net | graph-vs-graph: agree / disagree / net |
|---|---|---|---|
| graphfaker | auc | 10 / 0 / 10 | 2 / 0 / 2 |
| graph_first | auc | 8 / 0 / 8 | 0 / 0 / 0 |
| complexity | auc | 17 / 0 / 17 | 8 / 0 / 8 |
| literature | auc | 1 / 0 / 1 | 0 / 0 / 0 |
| round1_worlds | auc | 4 / 0 / 4 | 0 / 0 / 0 |
| graphfaker | cost_ratio | 12 / 0 / 12 | 4 / 0 / 4 |
| graph_first | cost_ratio | 8 / 0 / 8 | 0 / 0 / 0 |
| complexity | cost_ratio | 15 / 0 / 15 | 6 / 0 / 6 |
| literature | cost_ratio | 1 / 0 / 1 | 0 / 0 / 0 |
| round1_worlds | cost_ratio | 2 / 0 / 2 | 0 / 0 / 0 |

## elliptic_all  (prevalence 0.09761, 1083 test positives; nearest hardness: high|blend=0.2)

| hardness | metric | agree | disagree | unresolved | no prediction | tau | predicted order | observed order |
|---|---|---|---|---|---|---|---|---|
| low | auc | 7 | 2 | 8 | 4 | 0.43 | gin > mlp_nbr > graphsage > gat > logistic_nbr > logistic > mlp | gat > gin > graphsage > logistic_nbr > logistic > mlp_nbr > mlp |
| low | cost_ratio | 1 | 3 | 11 | 6 | 0.24 | gin > mlp_nbr > gat > graphsage > logistic_nbr > logistic > mlp | gat > gin > graphsage > logistic > mlp > logistic_nbr > mlp_nbr |
| low|blend=0.5 | auc | 7 | 0 | 9 | 5 | 0.43 | gin > mlp_nbr > gat > graphsage > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > logistic > mlp_nbr > mlp |
| low|blend=0.5 | cost_ratio | 2 | 2 | 13 | 4 | 0.24 | gin > gat > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic > mlp > logistic_nbr > mlp_nbr |
| low|blend=0.2 | auc | 6 | 0 | 8 | 7 | 0.33 | gin > mlp_nbr > gat > logistic_nbr > graphsage > mlp > logistic | gat > gin > graphsage > logistic_nbr > logistic > mlp_nbr > mlp |
| low|blend=0.2 | cost_ratio | 3 | 2 | 12 | 4 | 0.24 | gin > graphsage > gat > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic > mlp > logistic_nbr > mlp_nbr |
| medium | auc | 6 | 0 | 5 | 10 | 0.90 | gat > gin > graphsage > logistic_nbr > mlp_nbr > logistic > mlp | gat > gin > graphsage > logistic_nbr > logistic > mlp_nbr > mlp |
| medium | cost_ratio | 0 | 2 | 10 | 9 | 0.33 | gin > gat > logistic_nbr > graphsage > mlp_nbr > mlp > logistic | gat > gin > graphsage > logistic > mlp > logistic_nbr > mlp_nbr |
| medium|blend=0.5 | auc | 9 | 0 | 7 | 5 | 0.62 | gat > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > logistic > mlp_nbr > mlp |
| medium|blend=0.5 | cost_ratio | 3 | 2 | 11 | 5 | 0.43 | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic > mlp > logistic_nbr > mlp_nbr |
| medium|blend=0.2 | auc | 7 | 0 | 6 | 8 | 0.71 | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > logistic > mlp_nbr > mlp |
| medium|blend=0.2 | cost_ratio | 3 | 2 | 11 | 5 | 0.33 | gat > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic > mlp > logistic_nbr > mlp_nbr |
| high | auc | 8 | 0 | 6 | 7 | 0.71 | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > logistic > mlp_nbr > mlp |
| high | cost_ratio | 0 | 1 | 5 | 15 | 0.14 | mlp_nbr > gin > gat > graphsage > logistic_nbr > logistic > mlp | gat > gin > graphsage > logistic > mlp > logistic_nbr > mlp_nbr |
| high|blend=0.5 | auc | 9 | 0 | 7 | 5 | 0.71 | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > logistic > mlp_nbr > mlp |
| high|blend=0.5 | cost_ratio | 2 | 2 | 11 | 6 | 0.33 | gat > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic > mlp > logistic_nbr > mlp_nbr |
| high|blend=0.2 * | auc | 7 | 0 | 6 | 8 | 0.71 | gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic_nbr > logistic > mlp_nbr > mlp |
| high|blend=0.2 * | cost_ratio | 4 | 2 | 9 | 6 | 0.33 | gat > graphsage > gin > mlp_nbr > logistic_nbr > mlp > logistic | gat > gin > graphsage > logistic > mlp > logistic_nbr > mlp_nbr |
- disagree (cost_ratio, high|blend=0.2): logistic|logistic_nbr predicted logistic_nbr, observed logistic
- disagree (cost_ratio, high|blend=0.2): logistic|mlp_nbr predicted mlp_nbr, observed logistic

Predictors at the matched world (high|blend=0.2); net = agree - disagree, abstaining scores 0.

| predictor | metric | all: agree / disagree / net | graph-vs-graph: agree / disagree / net |
|---|---|---|---|
| graphfaker | auc | 7 / 0 / 7 | 2 / 0 / 2 |
| graph_first | auc | 5 / 0 / 5 | 0 / 0 / 0 |
| complexity | auc | 12 / 0 / 12 | 7 / 0 / 7 |
| literature | auc | 0 / 0 / 0 | 0 / 0 / 0 |
| round1_worlds | auc | 1 / 0 / 1 | 0 / 0 / 0 |
| graphfaker | cost_ratio | 4 / 2 / 2 | 4 / 0 / 4 |
| graph_first | cost_ratio | 0 / 2 / -2 | 0 / 0 / 0 |
| complexity | cost_ratio | 5 / 2 / 3 | 5 / 0 / 5 |
| literature | cost_ratio | 0 / 0 / 0 | 0 / 0 / 0 |
| round1_worlds | cost_ratio | 0 / 2 / -2 | 0 / 0 / 0 |

## ibm_aml_hi_small  (prevalence 0.01234, 1272 test positives; nearest hardness: high)

| hardness | metric | agree | disagree | unresolved | no prediction | tau | predicted order | observed order |
|---|---|---|---|---|---|---|---|---|
| low | auc | 28 | 1 | 1 | 6 | 0.72 | edge_gnn > edge_gnn_ports > gin > mlp_nbr > graphsage > gat > logistic_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| low | cost_ratio | 27 | 0 | 1 | 8 | 0.83 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > graphsage > logistic_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| low|blend=0.5 | auc | 26 | 1 | 2 | 7 | 0.78 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| low|blend=0.5 | cost_ratio | 26 | 1 | 3 | 6 | 0.72 | edge_gnn_ports > edge_gnn > gin > gat > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| low|blend=0.2 | auc | 26 | 0 | 1 | 9 | 0.83 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > logistic_nbr > graphsage > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| low|blend=0.2 | cost_ratio | 25 | 2 | 3 | 6 | 0.61 | edge_gnn_ports > edge_gnn > gin > graphsage > gat > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| medium | auc | 24 | 1 | 0 | 11 | 0.56 | edge_gnn > edge_gnn_ports > gat > gin > graphsage > logistic_nbr > mlp_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| medium | cost_ratio | 25 | 0 | 1 | 10 | 0.67 | edge_gnn_ports > edge_gnn > gin > gat > logistic_nbr > graphsage > mlp_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| medium|blend=0.5 | auc | 23 | 3 | 1 | 9 | 0.61 | edge_gnn > edge_gnn_ports > gat > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| medium|blend=0.5 | cost_ratio | 18 | 4 | 2 | 12 | 0.56 | edge_gnn_ports > gat > edge_gnn > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| medium|blend=0.2 | auc | 19 | 1 | 2 | 14 | 0.56 | edge_gnn > edge_gnn_ports > gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| medium|blend=0.2 | cost_ratio | 21 | 3 | 2 | 10 | 0.50 | gat > edge_gnn > edge_gnn_ports > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| high * | auc | 18 | 2 | 3 | 13 | 0.50 | edge_gnn > gat > edge_gnn_ports > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| high * | cost_ratio | 15 | 0 | 0 | 21 | 0.83 | edge_gnn > edge_gnn_ports > mlp_nbr > gin > gat > graphsage > logistic_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| high|blend=0.5 | auc | 17 | 4 | 2 | 13 | 0.39 | gat > edge_gnn > gin > edge_gnn_ports > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| high|blend=0.5 | cost_ratio | 14 | 6 | 2 | 14 | 0.22 | gat > gin > edge_gnn > mlp_nbr > graphsage > logistic_nbr > edge_gnn_ports > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| high|blend=0.2 | auc | 15 | 2 | 0 | 19 | 0.39 | gat > edge_gnn_ports > gin > graphsage > edge_gnn > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| high|blend=0.2 | cost_ratio | 12 | 6 | 3 | 15 | 0.33 | gat > edge_gnn_ports > graphsage > gin > edge_gnn > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
- disagree (auc, high): gat|logistic_nbr predicted gat, observed logistic_nbr
- disagree (auc, high): gat|mlp_nbr predicted gat, observed mlp_nbr

Predictors at the matched world (high); net = agree - disagree, abstaining scores 0.

| predictor | metric | all: agree / disagree / net | graph-vs-graph: agree / disagree / net |
|---|---|---|---|
| graphfaker | auc | 18 / 2 / 16 | 4 / 2 / 2 |
| graph_first | auc | 14 / 0 / 14 | 0 / 0 / 0 |
| complexity | auc | 27 / 6 / 21 | 13 / 6 / 7 |
| literature | auc | 0 / 0 / 0 | 0 / 0 / 0 |
| round1_worlds | auc | 8 / 0 / 8 | 0 / 0 / 0 |
| graphfaker | cost_ratio | 15 / 0 / 15 | 5 / 0 / 5 |
| graph_first | cost_ratio | 14 / 0 / 14 | 0 / 0 / 0 |
| complexity | cost_ratio | 27 / 5 / 22 | 13 / 5 / 8 |
| literature | cost_ratio | 1 / 0 / 1 | 1 / 0 / 1 |
| round1_worlds | cost_ratio | 6 / 0 / 6 | 0 / 0 / 0 |

## ibm_aml_li_small  (prevalence 0.00751, 1061 test positives; nearest hardness: high)

| hardness | metric | agree | disagree | unresolved | no prediction | tau | predicted order | observed order |
|---|---|---|---|---|---|---|---|---|
| low | auc | 29 | 1 | 0 | 6 | 0.67 | edge_gnn > edge_gnn_ports > gin > mlp_nbr > graphsage > gat > logistic_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| low | cost_ratio | 23 | 0 | 5 | 8 | 0.72 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > graphsage > logistic_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| low|blend=0.5 | auc | 27 | 1 | 1 | 7 | 0.83 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| low|blend=0.5 | cost_ratio | 22 | 2 | 6 | 6 | 0.61 | edge_gnn_ports > edge_gnn > gin > gat > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| low|blend=0.2 | auc | 25 | 0 | 2 | 9 | 0.89 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > logistic_nbr > graphsage > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| low|blend=0.2 | cost_ratio | 21 | 3 | 6 | 6 | 0.61 | edge_gnn_ports > edge_gnn > gin > graphsage > gat > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| medium | auc | 24 | 1 | 0 | 11 | 0.50 | edge_gnn > edge_gnn_ports > gat > gin > graphsage > logistic_nbr > mlp_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| medium | cost_ratio | 22 | 0 | 4 | 10 | 0.56 | edge_gnn_ports > edge_gnn > gin > gat > logistic_nbr > graphsage > mlp_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| medium|blend=0.5 | auc | 22 | 3 | 2 | 9 | 0.67 | edge_gnn > edge_gnn_ports > gat > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| medium|blend=0.5 | cost_ratio | 16 | 5 | 3 | 12 | 0.44 | edge_gnn_ports > gat > edge_gnn > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| medium|blend=0.2 | auc | 20 | 1 | 1 | 14 | 0.61 | edge_gnn > edge_gnn_ports > gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| medium|blend=0.2 | cost_ratio | 18 | 4 | 4 | 10 | 0.39 | gat > edge_gnn > edge_gnn_ports > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| high * | auc | 19 | 2 | 2 | 13 | 0.56 | edge_gnn > gat > edge_gnn_ports > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| high * | cost_ratio | 14 | 0 | 1 | 21 | 0.72 | edge_gnn > edge_gnn_ports > mlp_nbr > gin > gat > graphsage > logistic_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| high|blend=0.5 | auc | 16 | 4 | 3 | 13 | 0.44 | gat > edge_gnn > gin > edge_gnn_ports > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| high|blend=0.5 | cost_ratio | 12 | 6 | 4 | 14 | 0.11 | gat > gin > edge_gnn > mlp_nbr > graphsage > logistic_nbr > edge_gnn_ports > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| high|blend=0.2 | auc | 15 | 2 | 0 | 19 | 0.44 | gat > edge_gnn_ports > gin > graphsage > edge_gnn > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| high|blend=0.2 | cost_ratio | 9 | 7 | 5 | 15 | 0.22 | gat > edge_gnn_ports > graphsage > gin > edge_gnn > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
- disagree (auc, high): gat|logistic_nbr predicted gat, observed logistic_nbr
- disagree (auc, high): gat|mlp_nbr predicted gat, observed mlp_nbr

Predictors at the matched world (high); net = agree - disagree, abstaining scores 0.

| predictor | metric | all: agree / disagree / net | graph-vs-graph: agree / disagree / net |
|---|---|---|---|
| graphfaker | auc | 19 / 2 / 17 | 5 / 2 / 3 |
| graph_first | auc | 14 / 0 / 14 | 0 / 0 / 0 |
| complexity | auc | 27 / 5 / 22 | 13 / 5 / 8 |
| literature | auc | 0 / 0 / 0 | 0 / 0 / 0 |
| round1_worlds | auc | 8 / 0 / 8 | 0 / 0 / 0 |
| graphfaker | cost_ratio | 14 / 0 / 14 | 5 / 0 / 5 |
| graph_first | cost_ratio | 12 / 0 / 12 | 0 / 0 / 0 |
| complexity | cost_ratio | 22 / 6 / 16 | 10 / 5 / 5 |
| literature | cost_ratio | 0 / 0 / 0 | 0 / 0 / 0 |
| round1_worlds | cost_ratio | 6 / 0 / 6 | 0 / 0 / 0 |
