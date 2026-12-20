"""Edge models on the matched worlds with lookalike salaries marked recurring. Run from the root of a 1.7.0 checkout (51d394d):
python benchmarks/rank_agreement/leak_checks/recurring_flag/run.py benchmarks/rank_agreement/leak_checks/recurring_flag/results"""
import json, sys, time
from pathlib import Path
sys.path[:0] = [".", "examples"]
import polars as pl, torch
import graphfaker
import rank_agreement_study as S
out = Path(sys.argv[1]); P = json.load(open("benchmarks/rank_agreement/predictions_r2.json")); pr = P["protocol"]
torch.set_num_threads(8); print(graphfaker.__file__, flush=True)
for blend in (1.0, 0.2):
    for s in (1, 2, 3, 4, 5):
        f = out / f"high_{blend}_s{s}.json"
        if f.exists(): continue
        t0 = time.time()
        b = S._bank(0.01, "high", s, 2.0, None if blend == 1.0 else blend)
        t = b.tables.edges["TRANSFERS"]; odd = (pl.col("memo") == "salary") & ~pl.col("recurring")
        n = t.filter(odd).height; total = t.filter(pl.col("memo") == "salary").height
        b.tables.edges["TRANSFERS"] = t.with_columns(pl.col("recurring") | odd)
        rows = S.run_arms(S.from_fraud_run(b, s), s, ("edge_gnn", "edge_gnn_ports"), pr["miss_cost"], pr["epochs"], pr["hidden"], bootstrap=True)
        f.write_text(json.dumps({"hardness": "high", "blend": blend, "seed": s, "changed": n, "salaries": total, "rows": rows}))
        print(blend, s, "changed", n, "of", total, f"{time.time()-t0:.0f}s", {r["model"]: round(r["auc"], 4) for r in rows}, flush=True)
print("ALL_DONE")
