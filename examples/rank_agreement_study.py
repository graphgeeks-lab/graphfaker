"""Do GraphFaker worlds order detection methods the way public labelled data does?

A pre-registered rank-agreement study. Predictions are written and sealed before any public
data is touched; observations refuse to run without them.

0. **calibrate**, on GraphFaker only: check that the shared-format arms reproduce the
   paper's own heterogeneous arms on the same banks, before anything is predicted. The
   edge GNN's design (sum aggregation plus LayerNorm) was chosen this way: plain sum
   collapsed on merchants with thousands of payments, and mean reversed the paper's
   edge-GNN-against-GraphSAGE order at high hardness. See docs/rank-agreement.md:

       python examples/rank_agreement_study.py calibrate --scale 0.002 --hardness medium,high \
           --seeds 1,2 --out calibration.json

1. **predict**: run every arm on GraphFaker banks at each hardness and seed, record per pair
   of arms which wins (only where seed ranges separate them), and seal the file:

       python examples/rank_agreement_study.py predict --scale 0.01 --seeds 1,2,3 \\
           --patterns-per-20k 2 --calibration calibration.json --out predictions.json

2. **observe**: the same arms, the same training and pricing code, on a public dataset
   you have downloaded:

       python examples/rank_agreement_study.py observe --predictions predictions.json \\
           --dataset elliptic --path ./elliptic_bitcoin_dataset --elliptic-features local \\
           --out observed_elliptic_local.json
       python examples/rank_agreement_study.py observe --predictions predictions.json \\
           --dataset elliptic --path ./elliptic_bitcoin_dataset --elliptic-features all \\
           --out observed_elliptic_all.json
       python examples/rank_agreement_study.py observe --predictions predictions.json \\
           --dataset ibm_aml --path ./HI-Small_Trans.csv --out observed_ibm_hi_small.json

3. **compare**: pair by pair, per metric, against each hardness and against the hardness
   whose single-feature profile is nearest the dataset's:

       python examples/rank_agreement_study.py compare --predictions predictions.json \\
           --observed observed_*.json --out comparison.json

The arms, all on one homogeneous graph of money endpoints (see graphfaker.evaluation.tasks):

* ``logistic``, ``mlp``: the node's own features, no graph;
* ``logistic_nbr``, ``mlp_nbr``: plus the same hand-built neighbourhood features on every
  dataset, the like-with-like arm (Elliptic's ``all`` features already contain aggregates);
* ``graphsage``: two direction-aware GraphSAGE layers on own features;
* ``edge_gnn``: two direction-aware GINE layers that also read edge attributes, where the
  dataset has any (Elliptic's edges have none, so it is skipped there).

Training, threshold choice and pricing are imported from ``gnn_hardness_study.py``, so the
protocol is the paper's code, not a copy of it.

Needs ``pip install "graphfaker[pyg]"``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch_geometric.nn import GINEConv, SAGEConv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gnn_hardness_study as paper
from gnn_hardness_study import MISS_COSTS, summary, train_torch

import graphfaker
from graphfaker.domains import fraud
from graphfaker.domains.fraud.config import TYPOLOGIES
from graphfaker.evaluation import agreement
from graphfaker.evaluation.tasks import (
    NodeTask,
    from_fraud_run,
    hardness_profile,
    neighbourhood_features,
    read_elliptic,
    read_ibm_aml,
)

ARMS = ("logistic", "mlp", "logistic_nbr", "mlp_nbr", "graphsage", "edge_gnn")
#: The edge GNN as calibrated: sum keeps the counts a fan-in is made of, LayerNorm keeps a
#: merchant with thousands of payments from swamping the layer.
EDGE_GNN = {"aggr": "add", "norm": True}
#: What ``calibrate`` compares.
VARIANTS = {
    "sum": {"aggr": "add", "norm": False},
    "mean": {"aggr": "mean", "norm": False},
    "sum_ln": {"aggr": "add", "norm": True},
    "mean_ln": {"aggr": "mean", "norm": True},
}


class DirSAGE(torch.nn.Module):
    """GraphSAGE with separate weights for out- and in-edges, summed."""

    def __init__(self, hidden: int):
        super().__init__()
        self.f1, self.r1 = SAGEConv(-1, hidden), SAGEConv(-1, hidden)
        self.f2, self.r2 = SAGEConv(hidden, 2), SAGEConv(hidden, 2)

    def forward(self, x, ei, rei):
        h = F.relu(self.f1(x, ei) + self.r1(x, rei))
        return self.f2(h, ei) + self.r2(h, rei)


class DirGINE(torch.nn.Module):
    """Project nodes to ``hidden``, then two GINE layers per direction that read edge attributes."""

    def __init__(self, in_dim: int, hidden: int, edge_dim: int, aggr: str = "add", norm: bool = False):
        super().__init__()
        self.proj = torch.nn.Linear(in_dim, hidden)

        def conv():
            return GINEConv(torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                                torch.nn.Linear(hidden, hidden)), edge_dim=edge_dim, aggr=aggr)

        self.f1, self.r1, self.f2, self.r2 = conv(), conv(), conv(), conv()
        self.n1 = torch.nn.LayerNorm(hidden) if norm else torch.nn.Identity()
        self.n2 = torch.nn.LayerNorm(hidden) if norm else torch.nn.Identity()
        self.out = torch.nn.Linear(hidden, 2)

    def forward(self, x, ei, rei, ea):
        h = F.relu(self.proj(x))
        h = F.relu(self.n1(self.f1(h, ei, ea) + self.r1(h, rei, ea)))
        h = self.n2(self.f2(h, ei, ea) + self.r2(h, rei, ea))
        return self.out(h)


def run_arms(task: NodeTask, seed: int, arms: tuple[str, ...], miss_cost: float, epochs: int, hidden: int,
             edge_gnn: dict | None = None, label: str = "edge_gnn") -> list[dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    y = task.y
    tr, va, te = task.masks["train"], task.masks["val"], task.masks["test"]
    y_t = torch.tensor(np.where(y < 0, 0, y), dtype=torch.long)  # unknowns never enter a mask
    masks = (torch.tensor(tr), torch.tensor(va))
    weight = torch.tensor([1.0, float((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()))])
    nbr, _ = neighbourhood_features(task)
    inputs = {"": task.x, "_nbr": np.hstack([task.x, nbr])}
    out = []

    def record(name, p, started):
        out.append(summary(name, y, p, va, te, miss_cost, time.perf_counter() - started))

    for suffix, x in inputs.items():
        if f"logistic{suffix}" in arms:
            started = time.perf_counter()
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(x[tr], y[tr])
            record(f"logistic{suffix}", clf.predict_proba(x)[:, 1], started)
        if f"mlp{suffix}" in arms:
            started = time.perf_counter()
            xt = torch.tensor(x, dtype=torch.float32)
            mlp = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(),
                                      torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                      torch.nn.Linear(hidden, 2))
            record(f"mlp{suffix}", train_torch(mlp, lambda mlp=mlp, xt=xt: mlp(xt), y_t, masks, weight,
                                               epochs * 3, 0.005), started)

    xt = torch.tensor(task.x, dtype=torch.float32)
    ei = torch.tensor(task.edge_index, dtype=torch.long)
    rei = ei.flip(0)
    if "graphsage" in arms:
        started = time.perf_counter()
        gnn = DirSAGE(hidden)
        record("graphsage", train_torch(gnn, lambda: gnn(xt, ei, rei), y_t, masks, weight, epochs, 0.005), started)
    if "edge_gnn" in arms and task.edge_attr is not None and task.edge_attr.shape[1]:
        started = time.perf_counter()
        torch.manual_seed(seed)  # the same start whichever arms ran before it
        ea = torch.tensor(task.edge_attr, dtype=torch.float32)
        net = DirGINE(task.x.shape[1], hidden, ea.shape[1], **(edge_gnn or EDGE_GNN))
        record(label, train_torch(net, lambda: net(xt, ei, rei, ea), y_t, masks, weight, epochs, 0.005), started)
    return [{"dataset": task.name, "seed": seed, **r} for r in out]


def _protocol(args) -> dict:
    return {"arms": list(args.arms.split(",")), "miss_cost": args.miss_cost, "epochs": args.epochs,
            "hidden": args.hidden, "miss_costs": list(MISS_COSTS), "edge_gnn": EDGE_GNN}


def _bank(scale: float, hardness: str, seed: int, per_20k: float | None, attribute_blend: float | None = None):
    kwargs = {} if attribute_blend is None else {"attribute_blend": attribute_blend}
    if per_20k:
        accounts = fraud.FraudConfig(scale=scale).num_accounts
        n = max(1, round(per_20k * accounts / 20_000))
        kwargs["patterns"] = {t: n for t in TYPOLOGIES}
    return fraud.generate(scale=scale, seed=seed, hardness=hardness, **kwargs)


def _commit() -> str | None:
    """HEAD, with ``+dirty`` when the working tree has uncommitted changes, so a sealed file
    never names a commit that is not the code that produced it."""
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
                               capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None
    return f"{head}+dirty" if dirty else head


def _log(row: dict) -> None:
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                      if not isinstance(v, dict)}), flush=True)


# ------------------------------------------------------------------ steps


def predict(args) -> None:
    protocol = _protocol(args)
    # Checked first: an hour of worlds is not spent on a file that will be refused.
    calibration = None
    if args.calibration:
        cal = json.loads(args.calibration.read_text(encoding="utf-8"))
        if cal.get("kind") != "calibration" or not agreement.verify_seal(cal):
            raise SystemExit(f"{args.calibration}: not a sealed calibration file")
        calibration = {"sha256": cal["sha256"], "summary": cal["summary"], "chosen": EDGE_GNN}
    arms = tuple(protocol["arms"])
    levels, tasks = {}, {}
    for hardness in args.hardness.split(","):
        rows, profiles = [], []
        for seed in (int(s) for s in args.seeds.split(",")):
            task = from_fraud_run(_bank(args.scale, hardness, seed, args.patterns_per_20k), seed)
            profiles.append(hardness_profile(task))
            tasks.setdefault(hardness, []).append(task.summary())
            for r in run_arms(task, seed, arms, args.miss_cost, args.epochs, args.hidden):
                rows.append(r)
                _log(r)
        values = agreement.per_arm(rows, args.miss_cost)
        levels[hardness] = {
            "values": values,
            "pairs": {m: agreement.pairwise(values, m) for m in agreement.METRICS},
            "order": {m: agreement.mean_order(values, m) for m in agreement.METRICS},
            "profile": {k: round(float(np.mean([p[k] for p in profiles])), 4) for k in profiles[0]},
            "tasks": tasks[hardness],
            "rows": rows,
        }
    payload = agreement.seal({
        "kind": "predictions",
        "calibration": calibration,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "graphfaker_version": graphfaker.__version__,
        "git_commit": _commit(),
        "protocol": protocol,
        "worlds": {"scale": args.scale, "seeds": args.seeds, "patterns_per_20k": args.patterns_per_20k},
        "levels": levels,
    })  # fmt: skip
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"sealed {args.out} sha256={payload['sha256'][:16]}...", file=sys.stderr)


def calibrate(args) -> None:
    """The paper's heterogeneous arms and the shared-format arms on the same banks and the
    same account split. GraphFaker only: no public data is read here."""
    protocol = _protocol(args)
    variants = [v for v in args.variants.split(",") if v]
    rows = []
    for hardness in args.hardness.split(","):
        for seed in (int(s) for s in args.seeds.split(",")):
            reference = paper.one(args.scale, hardness, seed, args.miss_cost, args.epochs, args.hidden,
                                  args.patterns_per_20k, ("graphsage", "edge_gnn_nomemo"))
            task = from_fraud_run(_bank(args.scale, hardness, seed, args.patterns_per_20k), seed)
            degree = np.bincount(task.edge_index[1], minlength=task.num_nodes)
            found = [{**r, "arm": f"paper_{r['model']}"} for r in reference if r["model"] != "logistic"
                     and r["model"] != "mlp"]
            found += [{**r, "arm": "shared_graphsage"} for r in run_arms(task, seed, ("graphsage",), args.miss_cost,
                                                                          args.epochs, args.hidden)]
            for name in variants:
                found += [{**r, "arm": f"shared_edge_{name}"} for r in run_arms(
                    task, seed, ("edge_gnn",), args.miss_cost, args.epochs, args.hidden, VARIANTS[name])]
            for r in found:
                r.update({"hardness": hardness, "seed": seed, "max_in_degree": int(degree.max()),
                          "p99_in_degree": float(np.percentile(degree, 99))})
                rows.append(r)
                _log({k: v for k, v in r.items() if k in ("hardness", "seed", "arm", "auc", "ap", "cost", "seconds")})
    summary_ = {}
    for hardness in args.hardness.split(","):
        part = [r for r in rows if r["hardness"] == hardness]
        by_arm: dict[str, list[dict]] = {}
        for r in part:
            by_arm.setdefault(r["arm"], []).append({**r, "model": r["arm"]})
        values = agreement.per_arm([x for xs in by_arm.values() for x in xs], args.miss_cost)
        summary_[hardness] = {
            "values": values,
            "pairs": {m: agreement.pairwise(values, m) for m in agreement.METRICS},
        }
    payload = agreement.seal({
        "kind": "calibration",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "graphfaker_version": graphfaker.__version__,
        "git_commit": _commit(),
        "protocol": protocol,
        "worlds": {"scale": args.scale, "seeds": args.seeds, "patterns_per_20k": args.patterns_per_20k},
        "variants": {v: VARIANTS[v] for v in variants},
        "summary": summary_,
        "rows": rows,
    })  # fmt: skip
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"sealed {args.out} sha256={payload['sha256'][:16]}...", file=sys.stderr)


#: Own-feature signal round 2 targets, as the best single own-feature AUC (the profile
#: datasets are matched on). 0.85 is where Elliptic sits; 0.70 is halfway from the
#: round-1 worlds (about 0.55).
BLEND_TARGETS = (0.70, 0.85)


def calibrate_blend(args) -> None:
    """Own-feature signal against ``attribute_blend``, on GraphFaker only, to fix the levels
    round 2 uses. The graph is the same at every blend; only account attributes move."""
    blends = [float(b) for b in args.blends.split(",")]
    arms = tuple(a for a in args.arms.split(",") if a)
    rows = []
    for hardness in args.hardness.split(","):
        for seed in (int(s) for s in args.seeds.split(",")):
            for blend in blends:
                task = from_fraud_run(_bank(args.scale, hardness, seed, args.patterns_per_20k, blend), seed)
                row = {"hardness": hardness, "seed": seed, "attribute_blend": blend, **hardness_profile(task)}
                for r in run_arms(task, seed, arms, args.miss_cost, args.epochs, args.hidden):
                    row[f"{r['model']}_auc"] = r["auc"]
                rows.append(row)
                _log(row)
    table: dict[str, dict[str, dict[str, list[float]]]] = {}
    for r in rows:
        cell = table.setdefault(r["hardness"], {}).setdefault(str(r["attribute_blend"]), {})
        for key, value in r.items():
            if key not in ("hardness", "seed", "attribute_blend"):
                cell.setdefault(key, []).append(value)
    chosen = {}
    for target in BLEND_TARGETS:
        gap = {b: float(np.mean([abs(np.mean(table[h][str(b)]["own"]) - target) for h in table])) for b in blends}
        best = min(blends, key=lambda b: (gap[b], b))
        chosen[str(target)] = {"attribute_blend": best, "mean_gap": round(gap[best], 4)}
    payload = agreement.seal({
        "kind": "blend-calibration",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "graphfaker_version": graphfaker.__version__,
        "git_commit": _commit(),
        "worlds": {"scale": args.scale, "seeds": args.seeds, "patterns_per_20k": args.patterns_per_20k,
                   "hardness": args.hardness, "blends": blends},
        "measure": "own: best single own-feature AUC on train and validation nodes (hardness_profile)",
        "targets": list(BLEND_TARGETS),
        "rule": "per target, the blend whose mean own AUC is closest to it, averaged over hardness levels",
        "chosen": chosen,
        "table": table,
        "rows": rows,
    })  # fmt: skip
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"sealed {args.out} sha256={payload['sha256'][:16]}...", file=sys.stderr)
    for target, c in chosen.items():
        print(f"target own AUC {target}: attribute_blend {c['attribute_blend']} (mean gap {c['mean_gap']})")


def _load_predictions(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("kind") != "predictions" or not agreement.verify_seal(payload):
        raise SystemExit(f"{path}: not a sealed predictions file, or it was edited after sealing")
    return payload


def observe(args) -> None:
    predictions = _load_predictions(args.predictions)
    protocol = predictions["protocol"]
    arms = tuple(protocol["arms"])
    rows, summaries, profiles = [], [], []
    for seed in (int(s) for s in args.seeds.split(",")):
        if args.dataset == "elliptic":
            task = read_elliptic(args.path, features=args.elliptic_features)
        elif args.dataset == "ibm_aml":
            task = read_ibm_aml(args.path, seed=seed, limit_rows=args.limit_rows)
        else:
            raise SystemExit("--dataset is elliptic or ibm_aml")
        summaries.append(task.summary())
        if not profiles:
            profiles.append(hardness_profile(task))
        for r in run_arms(task, seed, arms, protocol["miss_cost"], protocol["epochs"], protocol["hidden"]):
            rows.append(r)
            _log(r)
    values = agreement.per_arm(rows, protocol["miss_cost"])
    payload = agreement.seal({
        "kind": "observation",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "predictions_sha256": predictions["sha256"],
        "dataset": summaries[0]["name"],
        "notes": task.notes,
        "tasks": summaries,
        "profile": profiles[0],
        "values": values,
        "rows": rows,
    })  # fmt: skip
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", file=sys.stderr)


def compare(args) -> None:
    predictions = _load_predictions(args.predictions)
    levels = predictions["levels"]
    report = {"predictions_sha256": predictions["sha256"], "datasets": {}}
    lines = []
    for path in args.observed:
        obs = json.loads(Path(path).read_text(encoding="utf-8"))
        if obs.get("predictions_sha256") != predictions["sha256"]:
            raise SystemExit(f"{path}: observed against different predictions")
        if not agreement.verify_seal(obs):
            raise SystemExit(f"{path}: edited after it was written")
        matched = agreement.nearest_hardness({h: lv["profile"] for h, lv in levels.items()}, obs["profile"])
        per_level = {h: agreement.compare(lv["values"], obs["values"]) for h, lv in levels.items()}
        report["datasets"][obs["dataset"]] = {"profile": obs["profile"], "matched_hardness": matched,
                                              "prevalence": obs["tasks"][0]["prevalence"],
                                              "test_positive": obs["tasks"][0]["test_positive"], "by_hardness": per_level}
        lines.append(f"\n## {obs['dataset']}  (prevalence {obs['tasks'][0]['prevalence']}, "
                     f"{obs['tasks'][0]['test_positive']} test positives; nearest hardness: {matched})\n")
        lines.append("| hardness | metric | agree | disagree | unresolved | no prediction | tau | predicted order | observed order |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for h, res in per_level.items():
            for m in agreement.METRICS:
                r = res[m]
                c = r["counts"]
                tau = "" if r["kendall_tau"] is None else f"{r['kendall_tau']:.2f}"
                mark = " *" if h == matched else ""
                lines.append(f"| {h}{mark} | {m} | {c['agree']} | {c['disagree']} | {c['unresolved']} | "
                             f"{c['no prediction']} | {tau} | {' > '.join(r['predicted_order'])} | "
                             f"{' > '.join(r['observed_order'])} |")
        res = per_level[matched]
        for m in agreement.METRICS:
            for p in res[m]["pairs"]:
                if p["verdict"] == "disagree":
                    lines.append(f"- disagree ({m}, {matched}): {p['pair']} predicted {p['predicted']}, observed {p['observed']}")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        args.out.with_suffix(".md").write_text(text + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)

    k = sub.add_parser("calibrate", help="shared-format arms against the paper's arms, GraphFaker only")
    k.add_argument("--scale", type=float, default=0.002)
    k.add_argument("--hardness", default="medium,high")
    k.add_argument("--seeds", default="1,2")
    k.add_argument("--patterns-per-20k", type=float, default=2.0)
    k.add_argument("--variants", default=",".join(VARIANTS))
    k.add_argument("--arms", default=",".join(ARMS))
    k.add_argument("--miss-cost", type=float, default=20.0)
    k.add_argument("--epochs", type=int, default=80)
    k.add_argument("--hidden", type=int, default=64)
    k.add_argument("--out", type=Path, default=Path("calibration.json"))

    b = sub.add_parser("calibrate-blend", help="own-feature signal against attribute_blend, GraphFaker only")
    b.add_argument("--scale", type=float, default=0.01)
    b.add_argument("--hardness", default="low,medium,high")
    b.add_argument("--seeds", default="1,2")
    b.add_argument("--blends", default="1,0.8,0.6,0.5,0.4,0.3,0.2,0.1,0")
    b.add_argument("--patterns-per-20k", type=float, default=2.0)
    b.add_argument("--arms", default="logistic,mlp")
    b.add_argument("--miss-cost", type=float, default=20.0)
    b.add_argument("--epochs", type=int, default=80)
    b.add_argument("--hidden", type=int, default=64)
    b.add_argument("--out", type=Path, default=Path("blend_calibration.json"))

    p = sub.add_parser("predict", help="run GraphFaker worlds and seal the predictions")
    p.add_argument("--scale", type=float, default=0.01)
    p.add_argument("--hardness", default="low,medium,high")
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--patterns-per-20k", type=float, default=2.0)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--miss-cost", type=float, default=20.0)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--calibration", type=Path, default=None, help="a sealed calibration file, embedded by hash")
    p.add_argument("--out", type=Path, default=Path("predictions.json"))

    o = sub.add_parser("observe", help="run the same arms on a public dataset")
    o.add_argument("--predictions", type=Path, required=True)
    o.add_argument("--dataset", choices=("elliptic", "ibm_aml"), required=True)
    o.add_argument("--path", type=Path, required=True)
    o.add_argument("--elliptic-features", choices=("local", "all"), default="local")
    o.add_argument("--limit-rows", type=int, default=None, help="ibm_aml: keep the earliest N transactions")
    o.add_argument("--seeds", default="1,2,3")
    o.add_argument("--out", type=Path, required=True)

    c = sub.add_parser("compare", help="pair by pair, predicted against observed")
    c.add_argument("--predictions", type=Path, required=True)
    c.add_argument("--observed", nargs="+", required=True)
    c.add_argument("--out", type=Path, default=None)

    for parser in (k, b, p, o):
        # torch's default takes every core, and on these graphs the threads fight: on a
        # 16-core machine a 5,000-account calibration took 75 s at the default and 10 s at 2,
        # with identical results. The paper's runs used 4.
        parser.add_argument("--threads", type=int, default=4, help="torch threads; 0 leaves torch's default")
    args = ap.parse_args(argv)
    if getattr(args, "threads", 0):
        torch.set_num_threads(args.threads)
    {"calibrate": calibrate, "calibrate-blend": calibrate_blend, "predict": predict, "observe": observe, "compare": compare}[args.step](args)


if __name__ == "__main__":
    main()
