"""Do synthetic worlds order methods the way a public dataset does?

The test is set up so it can fail:

1. **Predict.** Run every arm on GraphFaker banks at each hardness and several seeds, and
   write down, per pair of arms, which one wins. A pair is a *prediction* only when the two
   arms' seed ranges do not overlap; otherwise it is recorded as *no prediction*, because
   the worlds themselves did not separate them. The prediction file is sealed with a
   SHA-256 of its content.
2. **Observe.** Run the same arms, with the same training and pricing code, on the public
   dataset. The observation file carries the hash of the predictions it was run against.
3. **Compare.** Per pair: *agree*, *disagree*, *unresolved* (the public data did not
   separate them either) or *no prediction*. Kendall's tau between the mean orders is
   reported too, but with four to six arms it moves a lot on one swap, so the pairwise
   table is the result and tau is a summary.

Two metrics, kept apart: AUC (higher is better) and priced cost as a share of raising no
alerts at the declared miss cost (lower is better). The paper's point is that they can
disagree, so each gets its own prediction.

Nothing here needs torch.
"""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from typing import Any

import numpy as np

#: metric -> True when higher is better.
METRICS = {"auc": True, "cost_ratio": False}


def per_arm(rows: list[dict], miss_cost: float) -> dict[str, dict[str, list[float]]]:
    """Seed values of each metric per arm, from result rows that carry ``model``, ``auc``,
    ``by_miss_cost`` and ``alert_nothing_cost``."""
    out: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        arm = out.setdefault(r["model"], {"auc": [], "cost_ratio": []})
        arm["auc"].append(float(r["auc"]))
        # ``cost`` is priced at the run's declared miss cost; raising no alerts misses every
        # test positive, and the curve's entries say how many there were.
        weight, nothing = next(iter(r["alert_nothing_cost"].items()))
        positives = float(nothing) / float(weight)
        baseline = float(miss_cost) * positives
        arm["cost_ratio"].append(float(r["cost"]) / baseline if baseline else float("nan"))
    return out


def pairwise(values: dict[str, dict[str, list[float]]], metric: str) -> dict[str, str]:
    """For each pair ``a|b`` (sorted), ``a``, ``b`` or ``tie`` by seed ranges.

    ``a`` means a is better on every seed than b is on any: the ranges do not overlap.
    """
    higher = METRICS[metric]
    out = {}
    for a, b in combinations(sorted(values), 2):
        va = [v for v in values[a][metric] if np.isfinite(v)]
        vb = [v for v in values[b][metric] if np.isfinite(v)]
        if not va or not vb:
            out[f"{a}|{b}"] = "tie"
            continue
        if higher:
            winner = a if min(va) > max(vb) else b if min(vb) > max(va) else "tie"
        else:
            winner = a if max(va) < min(vb) else b if max(vb) < min(va) else "tie"
        out[f"{a}|{b}"] = winner
    return out


def mean_order(values: dict[str, dict[str, list[float]]], metric: str) -> list[str]:
    """Arms best first by mean."""
    sign = -1.0 if METRICS[metric] else 1.0
    return sorted(values, key=lambda a: sign * float(np.nanmean(values[a][metric])))


def kendall_tau(order_a: list[str], order_b: list[str]) -> float | None:
    """Kendall's tau over the arms both orders contain; ``None`` with fewer than two."""
    shared = [x for x in order_a if x in order_b]
    if len(shared) < 2:
        return None
    rank_b = {x: i for i, x in enumerate(o for o in order_b if o in shared)}
    concordant = discordant = 0
    for i, j in combinations(range(len(shared)), 2):
        if rank_b[shared[i]] < rank_b[shared[j]]:
            concordant += 1
        else:
            discordant += 1
    return (concordant - discordant) / (concordant + discordant)


def compare(predicted: dict[str, dict[str, list[float]]], observed: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """Pair by pair and as tau, per metric, over the arms both sides ran."""
    shared = sorted(set(predicted) & set(observed))
    p = {a: predicted[a] for a in shared}
    o = {a: observed[a] for a in shared}
    result: dict[str, Any] = {"arms": shared}
    for metric in METRICS:
        pred, obs = pairwise(p, metric), pairwise(o, metric)
        pairs = []
        for pair in sorted(pred):
            if pred[pair] == "tie":
                verdict = "no prediction"
            elif obs[pair] == "tie":
                verdict = "unresolved"
            else:
                verdict = "agree" if pred[pair] == obs[pair] else "disagree"
            pairs.append({"pair": pair, "predicted": pred[pair], "observed": obs[pair], "verdict": verdict})
        counts = {v: sum(x["verdict"] == v for x in pairs) for v in ("agree", "disagree", "unresolved", "no prediction")}
        decided = counts["agree"] + counts["disagree"]
        result[metric] = {
            "predicted_order": mean_order(p, metric),
            "observed_order": mean_order(o, metric),
            "kendall_tau": kendall_tau(mean_order(p, metric), mean_order(o, metric)),
            "pairs": pairs,
            "counts": counts,
            "agreement": round(counts["agree"] / decided, 3) if decided else None,
        }
    return result


def nearest_hardness(profiles: dict[str, dict[str, float]], target: dict[str, float]) -> str:
    """The hardness level whose single-feature profile is closest to the dataset's."""
    def distance(p):
        return sum((p[k] - target[k]) ** 2 for k in target)

    return min(profiles, key=lambda h: distance(profiles[h]))


# ------------------------------------------------------------------ sealing


def canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def seal(payload: dict) -> dict:
    """The payload with ``sha256`` of everything else in it."""
    body = {k: v for k, v in payload.items() if k != "sha256"}
    return {**body, "sha256": hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()}


def verify_seal(payload: dict) -> bool:
    return seal(payload)["sha256"] == payload.get("sha256")
