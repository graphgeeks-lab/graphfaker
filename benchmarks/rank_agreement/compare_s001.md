
## elliptic_local  (prevalence 0.09761, 1083 test positives; nearest hardness: high)

| hardness | metric | agree | disagree | unresolved | no prediction | tau | predicted order | observed order |
|---|---|---|---|---|---|---|---|---|
| low | auc | 6 | 1 | 2 | 1 | 0.60 | mlp_nbr > graphsage > logistic_nbr > mlp > logistic | graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| low | cost_ratio | 4 | 1 | 3 | 2 | 0.20 | mlp_nbr > graphsage > logistic_nbr > logistic > mlp | logistic_nbr > graphsage > mlp_nbr > mlp > logistic |
| medium | auc | 5 | 1 | 1 | 3 | 0.40 | logistic_nbr > mlp_nbr > graphsage > logistic > mlp | graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| medium | cost_ratio | 4 | 0 | 2 | 4 | 0.60 | logistic_nbr > mlp_nbr > graphsage > logistic > mlp | logistic_nbr > graphsage > mlp_nbr > mlp > logistic |
| high * | auc | 5 | 0 | 1 | 4 | 0.40 | logistic_nbr > mlp_nbr > graphsage > logistic > mlp | graphsage > logistic_nbr > mlp_nbr > mlp > logistic |
| high * | cost_ratio | 3 | 0 | 1 | 6 | 0.60 | mlp_nbr > logistic_nbr > graphsage > mlp > logistic | logistic_nbr > graphsage > mlp_nbr > mlp > logistic |

## elliptic_all  (prevalence 0.09761, 1083 test positives; nearest hardness: high)

| hardness | metric | agree | disagree | unresolved | no prediction | tau | predicted order | observed order |
|---|---|---|---|---|---|---|---|---|
| low | auc | 4 | 1 | 4 | 1 | 0.00 | mlp_nbr > graphsage > logistic_nbr > mlp > logistic | graphsage > logistic_nbr > logistic > mlp > mlp_nbr |
| low | cost_ratio | 0 | 4 | 4 | 2 | -0.40 | mlp_nbr > graphsage > logistic_nbr > logistic > mlp | logistic > graphsage > mlp > logistic_nbr > mlp_nbr |
| medium | auc | 3 | 0 | 4 | 3 | 0.20 | logistic_nbr > mlp_nbr > graphsage > logistic > mlp | graphsage > logistic_nbr > logistic > mlp > mlp_nbr |
| medium | cost_ratio | 0 | 2 | 4 | 4 | -0.40 | logistic_nbr > mlp_nbr > graphsage > logistic > mlp | logistic > graphsage > mlp > logistic_nbr > mlp_nbr |
| high * | auc | 3 | 0 | 3 | 4 | 0.20 | logistic_nbr > mlp_nbr > graphsage > logistic > mlp | graphsage > logistic_nbr > logistic > mlp > mlp_nbr |
| high * | cost_ratio | 0 | 2 | 2 | 6 | -0.80 | mlp_nbr > logistic_nbr > graphsage > mlp > logistic | logistic > graphsage > mlp > logistic_nbr > mlp_nbr |
- disagree (cost_ratio, high): logistic|logistic_nbr predicted logistic_nbr, observed logistic
- disagree (cost_ratio, high): logistic|mlp_nbr predicted mlp_nbr, observed logistic

## ibm_aml  (prevalence 0.01234, 1272 test positives; nearest hardness: high)

| hardness | metric | agree | disagree | unresolved | no prediction | tau | predicted order | observed order |
|---|---|---|---|---|---|---|---|---|
| low | auc | 13 | 1 | 0 | 1 | 0.73 | edge_gnn > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn > mlp_nbr > logistic_nbr > graphsage > logistic > mlp |
| low | cost_ratio | 12 | 0 | 1 | 2 | 0.87 | edge_gnn > mlp_nbr > graphsage > logistic_nbr > logistic > mlp | edge_gnn > mlp_nbr > logistic_nbr > graphsage > logistic > mlp |
| medium | auc | 11 | 0 | 1 | 3 | 0.87 | edge_gnn > logistic_nbr > mlp_nbr > graphsage > logistic > mlp | edge_gnn > mlp_nbr > logistic_nbr > graphsage > logistic > mlp |
| medium | cost_ratio | 10 | 0 | 1 | 4 | 0.87 | edge_gnn > logistic_nbr > mlp_nbr > graphsage > logistic > mlp | edge_gnn > mlp_nbr > logistic_nbr > graphsage > logistic > mlp |
| high * | auc | 8 | 0 | 0 | 7 | 0.87 | edge_gnn > logistic_nbr > mlp_nbr > graphsage > logistic > mlp | edge_gnn > mlp_nbr > logistic_nbr > graphsage > logistic > mlp |
| high * | cost_ratio | 6 | 0 | 0 | 9 | 0.87 | edge_gnn > mlp_nbr > logistic_nbr > graphsage > mlp > logistic | edge_gnn > mlp_nbr > logistic_nbr > graphsage > logistic > mlp |
