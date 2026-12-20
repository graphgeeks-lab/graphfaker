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

Observations, each run only against the committed predictions:
- `observed_elliptic_local.json`, `observed_elliptic_all.json`: Elliptic with own features and
  with all features, seeds 1 to 3, run against `predictions_s001.json` (hash embedded).
- `compare_elliptic.json`, `compare_elliptic.md`: their comparison. docs/rank-agreement.md
  (Run log) has the reading and the HI-Small decision.
- `observed_ibm_hi_small.json`: AMLworld HI-Small, full file, seeds 1 to 3.
- `compare_s001.json`, `compare_s001.md`: all three observations against `predictions_s001.json`.

Round 2:

- `blend_calibration_s001.json`: own-feature signal against `attribute_blend` at 100,000
  accounts, hardness low, medium and high, seeds 1 and 2. GraphFaker only. Chose 0.5 and 0.2.
- `literature_r2.json`: the literature rival, published orderings that map onto our arms
  (Weber et al. 2019 for Elliptic, Egressy et al. 2024 for AMLworld), with sources and the
  claims left out and why. Sealed into round 2's predictions with `--literature`.

Post-hoc checks, run after round 2 against the sealed predictions:

- `tail_check/`: AMLworld HI-Small and LI-Small without their last days, when nearly every transaction is laundering.
- `leak_checks/`: the round-2 worlds rerun with two traces removed that only planted data carried (opening dates,
  and the recurring flag on lookalike salaries). `leak_checks/README.md` has each reading rule and result, and
  `leak_checks/score.py` rescores them.
