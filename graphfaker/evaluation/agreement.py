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
#: Arms that use no graph at all. Every other arm is graph-aware, the hand-built
#: neighbourhood-feature arms included.
OWN_ARMS = frozenset({"logistic", "mlp"})
#: How a pair is decided: ``range`` (round 1) when the seed ranges do not overlap,
#: ``paired`` (round 2) when every seed, paired by index, favours the same arm.
RULES = ("range", "paired")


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


def pairwise(values: dict[str, dict[str, list[float]]], metric: str, rule: str = "range") -> dict[str, str]:
    """For each pair ``a|b`` (sorted), ``a``, ``b`` or ``tie``.

    ``range``: ``a`` when a is better on every seed than b is on any (the ranges do not
    overlap). ``paired``: ``a`` when a is better than b on every seed, seed by seed; values
    are paired by position, so both lists must come from the same seeds in the same order.
    With five seeds the chance that all favour one arm when neither is better is 1 in 16
    either way, 1 in 32 for a named arm.
    """
    if rule not in RULES:
        raise ValueError(f"rule is one of {RULES}, not {rule!r}")
    higher = METRICS[metric]
    out = {}
    for a, b in combinations(sorted(values), 2):
        if rule == "paired":
            out[f"{a}|{b}"] = _paired(values[a][metric], values[b][metric], a, b, higher)
            continue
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


def _paired(va: list[float], vb: list[float], a: str, b: str, higher: bool) -> str:
    x, y = np.asarray(va, dtype=float), np.asarray(vb, dtype=float)
    if x.size != y.size or x.size < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return "tie"
    diff = (x - y) if higher else (y - x)
    if (diff > 0).all():
        return a
    if (diff < 0).all():
        return b
    return "tie"


def pair_kind(pair: str) -> str:
    """``own-own``, ``own-graph`` or ``graph-graph``: the claim lives in the last kind."""
    a, b = pair.split("|")
    own = (a in OWN_ARMS) + (b in OWN_ARMS)
    return {2: "own-own", 1: "own-graph", 0: "graph-graph"}[own]


def score(calls: dict[str, str], observed: dict[str, str], kind: str | None = None) -> dict[str, int]:
    """One predictor's calls against what a dataset decided, over the pairs it ran.

    ``net`` is agreements minus disagreements: abstaining scores zero, so a predictor gains
    nothing by calling every pair or by calling none. ``kind`` restricts to one
    :func:`pair_kind`.
    """
    counts = {"agree": 0, "disagree": 0, "unresolved": 0, "no call": 0}
    for pair, seen in observed.items():
        if kind and pair_kind(pair) != kind:
            continue
        call = calls.get(pair, "tie")
        if call == "tie":
            counts["no call"] += 1
        elif seen == "tie":
            counts["unresolved"] += 1
        else:
            counts["agree" if call == seen else "disagree"] += 1
    return {**counts, "decided": counts["agree"] + counts["disagree"], "net": counts["agree"] - counts["disagree"]}


# ------------------------------------------------------------------ rival predictors

#: Most elaborate first: the "the fancier model wins" prior.
COMPLEXITY = ("edge_gnn_ports", "edge_gnn", "gat", "gin", "graphsage", "mlp_nbr", "logistic_nbr", "mlp", "logistic")


def graph_first(arms: list[str]) -> dict[str, str]:
    """Any graph-aware arm beats any own-features arm; no other call."""
    out = {}
    for a, b in combinations(sorted(arms), 2):
        if pair_kind(f"{a}|{b}") == "own-graph":
            out[f"{a}|{b}"] = b if a in OWN_ARMS else a
        else:
            out[f"{a}|{b}"] = "tie"
    return out


def from_order(order: list[str] | tuple[str, ...], arms: list[str]) -> dict[str, str]:
    """Every pair of arms in ``order`` (best first) called by it; arms not in it get no call."""
    rank = {a: i for i, a in enumerate(order)}
    out = {}
    for a, b in combinations(sorted(arms), 2):
        if a in rank and b in rank:
            out[f"{a}|{b}"] = a if rank[a] < rank[b] else b
        else:
            out[f"{a}|{b}"] = "tie"
    return out


def from_statements(statements: list[str], arms: list[str]) -> dict[str, str]:
    """Calls written as ``"winner>loser"``, e.g. from a paper; every other pair gets no call."""
    out = {f"{a}|{b}": "tie" for a, b in combinations(sorted(arms), 2)}
    for s in statements:
        winner, loser = (x.strip() for x in s.split(">"))
        pair = "|".join(sorted((winner, loser)))
        if pair in out:
            out[pair] = winner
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


def compare(predicted: dict[str, dict[str, list[float]]], observed: dict[str, dict[str, list[float]]],
            rule: str = "range", rivals: dict[str, dict[str, dict[str, str]]] | None = None) -> dict[str, Any]:
    """Pair by pair and as tau, per metric, over the arms both sides ran.

    ``rivals`` maps a predictor's name to its calls per metric; each is scored on the same
    observed pairs as the worlds, over all pairs and over graph-vs-graph pairs.
    """
    shared = sorted(set(predicted) & set(observed))
    p = {a: predicted[a] for a in shared}
    o = {a: observed[a] for a in shared}
    result: dict[str, Any] = {"arms": shared, "rule": rule}
    for metric in METRICS:
        pred, obs = pairwise(p, metric, rule), pairwise(o, metric, rule)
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
            "scores": {
                name: {"all": score(calls, obs), "graph-graph": score(calls, obs, "graph-graph")}
                for name, calls in {"graphfaker": pred, **{k: v[metric] for k, v in (rivals or {}).items()}}.items()
            },
        }
    return result


def nearest_hardness(profiles: dict[str, dict[str, float]], target: dict[str, float]) -> str:
    """The world (a hardness level, or a hardness and blend cell) whose single-feature
    profile is closest to the dataset's, over the profile's coordinates."""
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
