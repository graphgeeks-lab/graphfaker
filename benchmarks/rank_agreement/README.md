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

- `predictions_s001.json`: the sealed `predict` step at 100,000 accounts (scale 0.01),
  hardness low, medium and high, seeds 1 to 3, 80 epochs, 4 threads, built at commit 994900d.
  It embeds the calibration file's sha256 (d632222e...) and was committed before any observation
  run on Elliptic or AMLworld. Run time 1 h 08 min, peak memory 2.6 GB.

```bash
python examples/rank_agreement_study.py predict --scale 0.01 --hardness low,medium,high \
    --seeds 1,2,3 --patterns-per-20k 2 --threads 4 \
    --calibration benchmarks/rank_agreement/calibration_s0002.json \
    --out benchmarks/rank_agreement/predictions_s001.json
```

Observations of the real datasets go here next, run only against the committed predictions.
