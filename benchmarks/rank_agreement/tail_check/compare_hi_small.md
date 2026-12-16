
## ibm_aml_hi_small  (prevalence 0.01138, 1173 test positives; nearest hardness: high)

| hardness | metric | agree | disagree | unresolved | no prediction | tau | predicted order | observed order |
|---|---|---|---|---|---|---|---|---|
| low | auc | 28 | 1 | 1 | 6 | 0.67 | edge_gnn > edge_gnn_ports > gin > mlp_nbr > graphsage > gat > logistic_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| low | cost_ratio | 25 | 0 | 3 | 8 | 0.78 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > graphsage > logistic_nbr > logistic > mlp | edge_gnn > edge_gnn_ports > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| low|blend=0.5 | auc | 26 | 1 | 2 | 7 | 0.83 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| low|blend=0.5 | cost_ratio | 24 | 1 | 5 | 6 | 0.67 | edge_gnn_ports > edge_gnn > gin > gat > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| low|blend=0.2 | auc | 26 | 0 | 1 | 9 | 0.89 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > logistic_nbr > graphsage > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| low|blend=0.2 | cost_ratio | 23 | 2 | 5 | 6 | 0.56 | edge_gnn_ports > edge_gnn > gin > graphsage > gat > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| medium | auc | 24 | 1 | 0 | 11 | 0.50 | edge_gnn > edge_gnn_ports > gat > gin > graphsage > logistic_nbr > mlp_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| medium | cost_ratio | 24 | 0 | 2 | 10 | 0.61 | edge_gnn_ports > edge_gnn > gin > gat > logistic_nbr > graphsage > mlp_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| medium|blend=0.5 | auc | 23 | 3 | 1 | 9 | 0.67 | edge_gnn > edge_gnn_ports > gat > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| medium|blend=0.5 | cost_ratio | 17 | 4 | 3 | 12 | 0.50 | edge_gnn_ports > gat > edge_gnn > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| medium|blend=0.2 | auc | 19 | 1 | 2 | 14 | 0.61 | edge_gnn > edge_gnn_ports > gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| medium|blend=0.2 | cost_ratio | 19 | 3 | 4 | 10 | 0.56 | gat > edge_gnn > edge_gnn_ports > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| high * | auc | 18 | 2 | 3 | 13 | 0.56 | edge_gnn > gat > edge_gnn_ports > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| high * | cost_ratio | 14 | 0 | 1 | 21 | 0.89 | edge_gnn > edge_gnn_ports > mlp_nbr > gin > gat > graphsage > logistic_nbr > logistic > mlp | edge_gnn > edge_gnn_ports > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| high|blend=0.5 | auc | 17 | 4 | 2 | 13 | 0.44 | gat > edge_gnn > gin > edge_gnn_ports > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| high|blend=0.5 | cost_ratio | 13 | 5 | 4 | 14 | 0.28 | gat > gin > edge_gnn > mlp_nbr > graphsage > logistic_nbr > edge_gnn_ports > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
| high|blend=0.2 | auc | 15 | 2 | 0 | 19 | 0.44 | gat > edge_gnn_ports > gin > graphsage > edge_gnn > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| high|blend=0.2 | cost_ratio | 10 | 6 | 5 | 15 | 0.28 | gat > edge_gnn_ports > graphsage > gin > edge_gnn > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > gin > logistic_nbr > gat > graphsage > logistic > mlp |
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
| graphfaker | cost_ratio | 14 / 0 / 14 | 5 / 0 / 5 |
| graph_first | cost_ratio | 13 / 0 / 13 | 0 / 0 / 0 |
| complexity | cost_ratio | 24 / 5 / 19 | 11 / 5 / 6 |
| literature | cost_ratio | 0 / 0 / 0 | 0 / 0 / 0 |
| round1_worlds | cost_ratio | 6 / 0 / 6 | 0 / 0 / 0 |
