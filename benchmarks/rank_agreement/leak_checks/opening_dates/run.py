"""Low and medium worlds with no account opened during the period. Run from a 1.7.0 checkout (51d394d) of the repository root:
python benchmarks/rank_agreement/leak_checks/opening_dates/run.py benchmarks/rank_agreement/leak_checks/opening_dates/results"""
import datetime as dt, json, sys, time
from pathlib import Path
sys.path.insert(0, "examples")
import numpy as np, polars as pl, torch
import rank_agreement_study as S
out = Path(sys.argv[1]); torch.set_num_threads(8)
P = json.load(open("benchmarks/rank_agreement/predictions_r2.json")); pr = P["protocol"]
for blend in (1.0, 0.5, 0.2):
    for h in ("low", "medium"):
        for s in (1, 2, 3, 4, 5):
            f = out / f"{h}_{blend}_s{s}.json"
            if f.exists(): continue
            t0 = time.time()
            b = S._bank(0.01, h, s, 2.0, None if blend == 1.0 else blend)
            a = b.tables.nodes["Account"]; start = dt.date.fromisoformat(str(b.manifest.extra["fraud"]["period_start"])[:10])
            opened = a["opened_at"].to_list()
            fraud = set(b.truth["accounts"].filter(pl.col("is_fraud"))["account_id"].to_list())
            late = [i for i, d in enumerate(opened) if d >= start]
            pool = [i for i, (d, k) in enumerate(zip(opened, a["id"].to_list())) if d < start and k not in fraud]
            for i, j in zip(late, np.random.default_rng([s, 1612]).choice(pool, len(late))): opened[i] = a["opened_at"][int(j)]
            b.tables.nodes["Account"] = a.with_columns(pl.Series("opened_at", opened, dtype=pl.Date))
            task = S.from_fraud_run(b, s)
            rows = S.run_arms(task, s, tuple(pr["arms"]), pr["miss_cost"], pr["epochs"], pr["hidden"], bootstrap=True)
            f.write_text(json.dumps({"hardness": h, "blend": blend, "seed": s, "late": len(late), "rows": rows}))
            print(h, blend, s, "late", len(late), f"{time.time()-t0:.0f}s", {r["model"]: round(r["auc"], 3) for r in rows}, flush=True)
print("ALL_DONE")
