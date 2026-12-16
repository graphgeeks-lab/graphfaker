
## ibm_aml_li_small  (prevalence 0.00736, 1039 test positives; nearest hardness: high)

| hardness | metric | agree | disagree | unresolved | no prediction | tau | predicted order | observed order |
|---|---|---|---|---|---|---|---|---|
| low | auc | 29 | 1 | 0 | 6 | 0.67 | edge_gnn > edge_gnn_ports > gin > mlp_nbr > graphsage > gat > logistic_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| low | cost_ratio | 27 | 1 | 0 | 8 | 0.67 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > graphsage > logistic_nbr > logistic > mlp | edge_gnn > edge_gnn_ports > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| low|blend=0.5 | auc | 27 | 1 | 1 | 7 | 0.83 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| low|blend=0.5 | cost_ratio | 26 | 3 | 1 | 6 | 0.56 | edge_gnn_ports > edge_gnn > gin > gat > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| low|blend=0.2 | auc | 26 | 0 | 1 | 9 | 0.89 | edge_gnn_ports > edge_gnn > gin > mlp_nbr > gat > logistic_nbr > graphsage > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| low|blend=0.2 | cost_ratio | 25 | 4 | 1 | 6 | 0.56 | edge_gnn_ports > edge_gnn > gin > graphsage > gat > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| medium | auc | 24 | 1 | 0 | 11 | 0.50 | edge_gnn > edge_gnn_ports > gat > gin > graphsage > logistic_nbr > mlp_nbr > logistic > mlp | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| medium | cost_ratio | 25 | 1 | 0 | 10 | 0.50 | edge_gnn_ports > edge_gnn > gin > gat > logistic_nbr > graphsage > mlp_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| medium|blend=0.5 | auc | 23 | 3 | 1 | 9 | 0.67 | edge_gnn > edge_gnn_ports > gat > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| medium|blend=0.5 | cost_ratio | 18 | 4 | 2 | 12 | 0.39 | edge_gnn_ports > gat > edge_gnn > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| medium|blend=0.2 | auc | 20 | 1 | 1 | 14 | 0.61 | edge_gnn > edge_gnn_ports > gat > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| medium|blend=0.2 | cost_ratio | 21 | 3 | 2 | 10 | 0.44 | gat > edge_gnn > edge_gnn_ports > gin > mlp_nbr > graphsage > logistic_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| high * | auc | 19 | 3 | 1 | 13 | 0.56 | edge_gnn > gat > edge_gnn_ports > gin > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| high * | cost_ratio | 15 | 0 | 0 | 21 | 0.78 | edge_gnn > edge_gnn_ports > mlp_nbr > gin > gat > graphsage > logistic_nbr > logistic > mlp | edge_gnn > edge_gnn_ports > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| high|blend=0.5 | auc | 17 | 5 | 1 | 13 | 0.44 | gat > edge_gnn > gin > edge_gnn_ports > graphsage > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| high|blend=0.5 | cost_ratio | 14 | 5 | 3 | 14 | 0.17 | gat > gin > edge_gnn > mlp_nbr > graphsage > logistic_nbr > edge_gnn_ports > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
| high|blend=0.2 | auc | 15 | 2 | 0 | 19 | 0.44 | gat > edge_gnn_ports > gin > graphsage > edge_gnn > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn_ports > edge_gnn > mlp_nbr > gin > logistic_nbr > gat > graphsage > mlp > logistic |
| high|blend=0.2 | cost_ratio | 12 | 7 | 2 | 15 | 0.17 | gat > edge_gnn_ports > graphsage > gin > edge_gnn > mlp_nbr > logistic_nbr > mlp > logistic | edge_gnn > edge_gnn_ports > mlp_nbr > logistic_nbr > gin > graphsage > gat > logistic > mlp |
- disagree (auc, high): edge_gnn|edge_gnn_ports predicted edge_gnn, observed edge_gnn_ports
- disagree (auc, high): gat|logistic_nbr predicted gat, observed logistic_nbr
- disagree (auc, high): gat|mlp_nbr predicted gat, observed mlp_nbr

Predictors at the matched world (high); net = agree - disagree, abstaining scores 0.

| predictor | metric | all: agree / disagree / net | graph-vs-graph: agree / disagree / net |
|---|---|---|---|
| graphfaker | auc | 19 / 3 / 16 | 5 / 3 / 2 |
| graph_first | auc | 14 / 0 / 14 | 0 / 0 / 0 |
| complexity | auc | 29 / 6 / 23 | 15 / 6 / 9 |
| literature | auc | 1 / 0 / 1 | 1 / 0 / 1 |
| round1_worlds | auc | 8 / 0 / 8 | 0 / 0 / 0 |
| graphfaker | cost_ratio | 15 / 0 / 15 | 5 / 0 / 5 |
| graph_first | cost_ratio | 14 / 0 / 14 | 0 / 0 / 0 |
| complexity | cost_ratio | 26 / 7 / 19 | 12 / 7 / 5 |
| literature | cost_ratio | 0 / 0 / 0 | 0 / 0 / 0 |
| round1_worlds | cost_ratio | 6 / 0 / 6 | 0 / 0 / 0 |
