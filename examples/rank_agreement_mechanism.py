"""Post-hoc mechanism study for the round-2 rank-agreement result.

Not part of the pre-registered test. Round 2 found that GraphFaker's matched worlds over-rate
graphsage (mean aggregation) and gat (attention) on AMLworld, where both fall below the
hand-built neighbourhood features, while the low-hardness worlds rank them as AMLworld does.
The hypothesis is that AMLworld's labels carry count signal (how many transactions or partners
an account has) that normalised aggregators discard and the high worlds blend away. This script
separates that from its confounds on the round-2 splits, seeds and test resamples:

- counts alone: logistic regression on transaction degrees, partner counts, or both;
- the neighbourhood model without its counts, and separately without its amounts;
- graphsage and gat given the four count features, and given the same features shuffled
  across nodes (a control for extra inputs);
- the gin layout with mean aggregation in place of sum, with and without the count features;
- on AMLworld, how far account labels alone explain a degree effect: the positive rate by
  degree against 1 - (1 - q)^d, q being the share of laundering transactions.

Baseline arms (mlp_nbr, graphsage, gat, gin) are rerun on worlds, where they are cheap, and read
from ``observed_r2_ibm_hi_small.json`` on AMLworld, where the code, seeds and resamples are the
same. Nothing here changes a sealed file.

    python examples/rank_agreement_mechanism.py worlds --hardness low,high --seeds 1,2,3,4,5 \
        --out benchmarks/rank_agreement/mechanism_worlds.json
    python examples/rank_agreement_mechanism.py ibm --path ../datasets/HI-Small_Trans.csv \
        --seeds 1,2,3,4,5 --baseline benchmarks/rank_agreement/observed_r2_ibm_hi_small.json \
        --out benchmarks/rank_agreement/mechanism_hi_small.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch_geometric.nn import GINConv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnn_hardness_study import summary, train_torch
from rank_agreement_study import DirGAT, DirSAGE, _bank, _commit, test_resample

from graphfaker.evaluation.tasks import NodeTask, from_fraud_run, neighbourhood_features, read_ibm_aml

MISS_COST, EPOCHS, HIDDEN, LR = 20.0, 80, 64, 0.005
BASELINES = ("mlp_nbr", "graphsage", "gat", "gin")


class DirGINAggr(torch.nn.Module):
    """``DirGIN``'s layout (projection, two layers per direction, LayerNorm) with the
    aggregation as a parameter, so sum and mean differ in nothing else."""

    def __init__(self, in_dim: int, hidden: int, aggr: str):
        super().__init__()
        self.proj = torch.nn.Linear(in_dim, hidden)

        def conv():
            return GINConv(torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                               torch.nn.Linear(hidden, hidden)), aggr=aggr)

        self.f1, self.r1, self.f2, self.r2 = conv(), conv(), conv(), conv()
        self.n1, self.n2 = torch.nn.LayerNorm(hidden), torch.nn.LayerNorm(hidden)
        self.out = torch.nn.Linear(hidden, 2)

    def forward(self, x, ei, rei):
        h = F.relu(self.proj(x))
        h = F.relu(self.n1(self.f1(h, ei) + self.r1(h, rei)))
        h = self.n2(self.f2(h, ei) + self.r2(h, rei))
        return self.out(h)


def run_variants(task: NodeTask, seed: int, with_baselines: bool) -> list[dict]:
    y = task.y
    tr, va = task.masks["train"], task.masks["val"]
    te = test_resample(task, seed)
    y_t = torch.tensor(np.where(y < 0, 0, y), dtype=torch.long)
    masks = (torch.tensor(tr), torch.tensor(va))
    weight = torch.tensor([1.0, float((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()))])
    nbr, names = neighbourhood_features(task)
    col = {n: i for i, n in enumerate(names)}
    degrees = [col["out_degree"], col["in_degree"]]
    partners = [col["out_partners"], col["in_partners"]]
    counts = degrees + partners
    amounts = [i for n, i in col.items() if "_mean_" in n or "_max_" in n]
    rest = [i for i in range(nbr.shape[1]) if i not in counts]
    no_amounts = [i for i in range(nbr.shape[1]) if i not in amounts]
    c = nbr[:, counts]
    shuffled = c[np.random.default_rng([seed, 7]).permutation(c.shape[0])]
    out = []

    def record(name, p, started):
        out.append(summary(name, y, p, va, te, MISS_COST, time.perf_counter() - started))

    def logistic(name, x):
        started = time.perf_counter()
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(x[tr], y[tr])
        record(name, clf.predict_proba(x)[:, 1], started)

    def mlp(name, x):
        started = time.perf_counter()
        torch.manual_seed(seed)
        xt = torch.tensor(x, dtype=torch.float32)
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], HIDDEN), torch.nn.ReLU(),
                                  torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 2))
        record(name, train_torch(net, lambda: net(xt), y_t, masks, weight, EPOCHS * 3, LR), started)

    ei = torch.tensor(task.edge_index, dtype=torch.long)
    rei = ei.flip(0)

    def gnn(name, make, x):
        started = time.perf_counter()
        torch.manual_seed(seed)
        xt = torch.tensor(x, dtype=torch.float32)
        net = make(x.shape[1])
        record(name, train_torch(net, lambda: net(xt, ei, rei), y_t, masks, weight, EPOCHS, LR), started)

    torch.manual_seed(seed)
    np.random.seed(seed)
    logistic("count_degrees", nbr[:, degrees])
    logistic("count_partners", nbr[:, partners])
    logistic("count_all", c)
    mlp("mlp_nbr_no_counts", np.hstack([task.x, nbr[:, rest]]))
    if amounts:
        mlp("mlp_nbr_no_amounts", np.hstack([task.x, nbr[:, no_amounts]]))
    x_counts = np.hstack([task.x, c])
    x_shuffled = np.hstack([task.x, shuffled])
    gnn("graphsage_counts", lambda d: DirSAGE(HIDDEN), x_counts)
    gnn("gat_counts", lambda d: DirGAT(d, HIDDEN), x_counts)
    gnn("gat_shuffled_counts", lambda d: DirGAT(d, HIDDEN), x_shuffled)
    gnn("gin_mean", lambda d: DirGINAggr(d, HIDDEN, "mean"), task.x)
    gnn("gin_mean_counts", lambda d: DirGINAggr(d, HIDDEN, "mean"), x_counts)
    if with_baselines:
        mlp("mlp_nbr", np.hstack([task.x, nbr]))
        gnn("graphsage", lambda d: DirSAGE(HIDDEN), task.x)
        gnn("gat", lambda d: DirGAT(d, HIDDEN), task.x)
        gnn("gin", lambda d: DirGINAggr(d, HIDDEN, "add"), task.x)
    return [{"dataset": task.name, "seed": seed, "test_bootstrap": True, **r} for r in out]


def exposure(path: Path, task: NodeTask) -> dict:
    """Positive rate by transaction degree against 1 - (1 - q)^d: how much of a degree effect
    the any-laundering-transaction account label produces on its own."""
    import pandas as pd

    df = pd.read_csv(path, usecols=["Is Laundering"])
    q = float(df["Is Laundering"].mean())
    src, dst = task.edge_index
    deg = np.bincount(np.concatenate([src, dst]), minlength=task.num_nodes)
    lab = task.y >= 0
    bins = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 10**9)]
    rows = []
    for lo, hi in bins:
        m = lab & (deg >= lo) & (deg <= hi)
        if m.sum():
            d = deg[m].astype(float)
            rows.append({"degree": f"{lo}-{hi}" if hi < 10**9 else f"{lo}+", "accounts": int(m.sum()),
                         "positive_rate": float(task.y[m].mean()),
                         "label_only_rate": float(np.mean(1 - (1 - q) ** d))})
    return {"q_laundering_share": q, "by_degree": rows}


def to_values(rows: list[dict]) -> dict[str, dict[str, dict[int, float]]]:
    out: dict = {}
    for r in rows:
        nothing = float(r["alert_nothing_cost"][str(MISS_COST)])
        v = out.setdefault(r["model"], {"auc": {}, "cost_ratio": {}})
        v["auc"][r["seed"]] = float(r["auc"])
        v["cost_ratio"][r["seed"]] = float(r["cost"]) / nothing if nothing else float("nan")
    return out


def contrasts(values: dict) -> list[dict]:
    """Paired differences, seed by seed. Positive means the first arm is better (higher AUC,
    lower cost)."""
    pairs = [
        ("count_all", "mlp_nbr"), ("mlp_nbr_no_counts", "mlp_nbr"), ("mlp_nbr_no_amounts", "mlp_nbr"),
        ("graphsage_counts", "graphsage"), ("gat_counts", "gat"), ("gat_shuffled_counts", "gat"),
        ("gin_mean", "gin"), ("gin_mean_counts", "gin_mean"), ("gin_mean_counts", "gin"),
        ("gat_counts", "mlp_nbr"), ("graphsage_counts", "mlp_nbr"),
    ]
    out = []
    for a, b in pairs:
        if a not in values or b not in values:
            continue
        for metric, sign in (("auc", 1.0), ("cost_ratio", -1.0)):
            seeds = sorted(set(values[a][metric]) & set(values[b][metric]))
            d = [sign * (values[a][metric][s] - values[b][metric][s]) for s in seeds]
            out.append({"a": a, "b": b, "metric": metric, "mean_a": float(np.mean([values[a][metric][s] for s in seeds])),
                        "mean_b": float(np.mean([values[b][metric][s] for s in seeds])),
                        "mean_gain": float(np.mean(d)), "seeds_a_better": int(sum(x > 0 for x in d)),
                        "seeds": len(d)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worlds")
    w.add_argument("--hardness", default="low,high")
    w.add_argument("--scale", type=float, default=0.01)
    w.add_argument("--patterns-per-20k", type=float, default=2.0)
    i = sub.add_parser("ibm")
    i.add_argument("--path", required=True)
    i.add_argument("--baseline", required=True)
    for p in (w, i):
        p.add_argument("--seeds", default="1,2,3,4,5")
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seeds = [int(s) for s in args.seeds.split(",")]
    result = {"kind": "post-hoc mechanism study, not pre-registered", "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
              "git_commit": _commit(), "protocol": {"miss_cost": MISS_COST, "epochs": EPOCHS, "hidden": HIDDEN,
                                                    "test_bootstrap": True}, "datasets": {}}
    if args.cmd == "worlds":
        for h in args.hardness.split(","):
            rows = []
            for s in seeds:
                task = from_fraud_run(_bank(args.scale, h, s, args.patterns_per_20k), s)
                rows += run_variants(task, s, with_baselines=True)
                print(f"{h} seed {s} done", flush=True)
            v = to_values(rows)
            result["datasets"][f"world_{h}"] = {"rows": rows, "contrasts": contrasts(v)}
    else:
        base = json.load(open(args.baseline))
        rows = [r for r in base["rows"] if r["model"] in BASELINES and r["seed"] in seeds]
        expo = None
        for s in seeds:
            task = read_ibm_aml(args.path, s)
            if expo is None:
                expo = exposure(Path(args.path), task)
            rows += run_variants(task, s, with_baselines=False)
            print(f"seed {s} done", flush=True)
            Path(args.out).write_text(json.dumps({**result, "partial": True, "datasets": {task.name: {"rows": rows}}}))
        v = to_values(rows)
        result["datasets"][task.name] = {"rows": rows, "contrasts": contrasts(v), "exposure": expo,
                                         "baselines_from": base.get("sha256")}
    Path(args.out).write_text(json.dumps(result, indent=1))
    for name, d in result["datasets"].items():
        print(f"\n## {name}")
        for c in d["contrasts"]:
            print(f"{c['a']:22} vs {c['b']:12} {c['metric']:10} {c['mean_a']:.3f} vs {c['mean_b']:.3f} "
                  f"gain {c['mean_gain']:+.3f}  ({c['seeds_a_better']}/{c['seeds']} seeds)")


if __name__ == "__main__":
    main()
