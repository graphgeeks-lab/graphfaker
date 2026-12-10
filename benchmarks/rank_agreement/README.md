# Rank-agreement study: results

Sealed outputs of `examples/rank_agreement_study.py`. Each JSON file carries a `sha256` of its
own content (`graphfaker.evaluation.agreement.verify_seal`), so an edited file is detectable.

- `calibration_s0002.json`: the `calibrate` step at 20,000 accounts (scale 0.002), hardness
  medium and high, seeds 1 and 2, 80 epochs, 4 threads. GraphFaker only. It chose the edge
  GNN's design (sum aggregation plus LayerNorm); docs/rank-agreement.md has the table and the
  criterion.

```bash
python examples/rank_agreement_study.py calibrate --scale 0.002 --hardness medium,high \
    --seeds 1,2 --threads 4 --out benchmarks/rank_agreement/calibration_s0002.json
```

Predictions go here next, committed before any observation is run.
