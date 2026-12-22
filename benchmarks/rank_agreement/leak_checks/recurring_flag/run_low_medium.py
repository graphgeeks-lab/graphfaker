"""Edge models on the unblended low and medium worlds with both corrections. Run from the root of a 1.7.0 checkout (51d394d):
python benchmarks/rank_agreement/leak_checks/recurring_flag/run_low_medium.py benchmarks/rank_agreement/leak_checks/recurring_flag/results"""
import datetime as dt, json, sys, time
from pathlib import Path
sys.path[:0] = [".", "examples"]
import numpy as np, polars as pl, torch
import graphfaker
import rank_agreement_study as S
out = Path(sys.argv[1]); P = json.load(open("benchmarks/rank_agreement/predictions_r2.json")); pr = P["protocol"]
torch.set_num_threads(8); print(graphfaker.__file__, flush=True)
for h in ("low", "medium"):
    for s in (1, 2, 3, 4, 5):
        f = out / f"{h}_1.0_s{s}.json"
        if f.exists(): continue
        t0 = time.time()
        b = S._bank(0.01, h, s, 2.0, None)
        # opening dates: identical to opening-date-check/run.py
        a = b.tables.nodes["Account"]; start = dt.date.fromisoformat(str(b.manifest.extra["fraud"]["period_start"])[:10])
        opened = a["opened_at"].to_list()
        fraud = set(b.truth["accounts"].filter(pl.col("is_fraud"))["account_id"].to_list())
        late = [i for i, d in enumerate(opened) if d >= start]
        pool = [i for i, (d, k) in enumerate(zip(opened, a["id"].to_list())) if d < start and k not in fraud]
        for i, j in zip(late, np.random.default_rng([s, 1612]).choice(pool, len(late))): opened[i] = a["opened_at"][int(j)]
        b.tables.nodes["Account"] = a.with_columns(pl.Series("opened_at", opened, dtype=pl.Date))
        # recurring flag: identical to run.py
        t = b.tables.edges["TRANSFERS"]; odd = (pl.col("memo") == "salary") & ~pl.col("recurring")
        n = t.filter(odd).height; total = t.filter(pl.col("memo") == "salary").height
        b.tables.edges["TRANSFERS"] = t.with_columns(pl.col("recurring") | odd)
        rows = S.run_arms(S.from_fraud_run(b, s), s, ("edge_gnn", "edge_gnn_ports"), pr["miss_cost"], pr["epochs"], pr["hidden"], bootstrap=True)
        f.write_text(json.dumps({"hardness": h, "blend": 1.0, "seed": s, "late": len(late), "changed": n, "salaries": total, "rows": rows}))
        print(h, s, "late", len(late), "changed", n, "of", total, f"{time.time()-t0:.0f}s", {r["model"]: round(r["auc"], 4) for r in rows}, flush=True)
print("ALL_DONE")
