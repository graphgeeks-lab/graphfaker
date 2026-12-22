"""Score the two post-hoc leak checks of the rank-agreement study against the sealed round-2 predictions.

Prints the net scores reported in the paper's Sections VII-E and VII-F (Tables VII and X):

1. opening dates: the 30 low and medium worlds rerun with no account opened during the period;
2. recurring flag: both edge models on the two matched worlds with lookalike salaries marked recurring;
3. both corrections together on the unblended low and medium worlds.

Run from the repository root:  python benchmarks/rank_agreement/leak_checks/score.py
Scoring needs no training, so any recent graphfaker works; the reruns themselves need 1.7.0 (see README.md).
"""

import json
from pathlib import Path

import numpy as np

from graphfaker.evaluation.agreement import COMPLEXITY, METRICS, from_order, pairwise, per_arm, score, verify_seal

HERE = Path(__file__).parent
STUDY = HERE.parent
MISS_COST = 20.0

SEALED = json.loads((STUDY / "predictions_r2.json").read_text())
assert verify_seal(SEALED), "predictions_r2.json does not match its seal"
LEVELS = SEALED["levels"]
TARGETS = {name: json.loads((STUDY / f"observed_r2_{file}.json").read_text())["values"]
           for name, file in (("Elliptic, local", "elliptic_local"), ("Elliptic, all", "elliptic_all"),
                              ("HI-Small", "ibm_hi_small"), ("LI-Small", "ibm_li_small"))}
TRIMMED = {name: json.loads((STUDY / "tail_check" / f"{file}.json").read_text())["values"]
           for name, file in (("HI-Small, no last days", "hi_small"), ("LI-Small, no last days", "li_small"))}


def net(pred, obs):
    """Net score (agree minus disagree) of one world's calls on one target, summed over AUC and cost."""
    arms = sorted(set(pred) & set(obs))
    total = 0
    for m in METRICS:
        total += score(pairwise({a: pred[a] for a in arms}, m, "paired"),
                       pairwise({a: obs[a] for a in arms}, m, "paired"))["net"]
    return total


def complexity(obs):
    return sum(score(from_order(COMPLEXITY, list(obs)), pairwise(obs, m, "paired"))["net"] for m in METRICS)


def changed(before, after):
    return sum(1 for m in METRICS for k, v in pairwise(before, m, "paired").items()
               if pairwise(after, m, "paired")[k] != v)


def load(folder, pattern, n_arms):
    rows = []
    for seed in range(1, 6):
        j = json.loads((HERE / folder / "results" / pattern.format(seed=seed)).read_text())
        assert j["seed"] == seed and len(j["rows"]) == n_arms
        rows += j["rows"]
    return per_arm(rows, MISS_COST)


def opening_dates():
    print("1. Opening dates: net score (AUC + cost), sealed -> corrected")
    corrected = {}
    for h in ("low", "medium"):
        for blend in (1.0, 0.5, 0.2):
            level = h if blend == 1.0 else f"{h}|blend={blend}"
            corrected[level] = load("opening_dates", f"{h}_{blend}_s{{seed}}.json", 9)
    for name, obs in {**TARGETS, **TRIMMED}.items():
        cells = "  ".join(f"{lv} {net(LEVELS[lv]['values'], obs)}->{net(v, obs)}" for lv, v in corrected.items())
        print(f"  {name:24} {cells}  | complexity {complexity(obs)}")
    print("  paired calls changed of 72:", {lv: changed(LEVELS[lv]["values"], v) for lv, v in corrected.items()})
    return corrected


def recurring_flag():
    print("\n2. Recurring flag on the matched worlds: net score, sealed -> corrected")
    fixed = {}
    for blend, level in ((1.0, "high"), (0.2, "high|blend=0.2")):
        fixed[level] = {**LEVELS[level]["values"], **load("recurring_flag", f"high_{blend}_s{{seed}}.json", 2)}
    matched = {"Elliptic, local": "high|blend=0.2", "Elliptic, all": "high|blend=0.2", "HI-Small": "high", "LI-Small": "high",
               "HI-Small, no last days": "high", "LI-Small, no last days": "high"}
    for label, names in (("full files", list(TARGETS)),
                         ("without the last days", ["Elliptic, local", "Elliptic, all", *TRIMMED])):
        sealed = fixed_total = comp = 0
        for name in names:
            obs = {**TARGETS, **TRIMMED}[name]
            level = matched[name]
            s, f, c = net(LEVELS[level]["values"], obs), net(fixed[level], obs), complexity(obs)
            sealed += s
            fixed_total += f
            comp += c
            print(f"  {name:24} {s} -> {f}  | complexity {c}")
        print(f"  total, {label}: {sealed} -> {fixed_total}  | complexity {comp}")
    print("  paired calls changed of 72:", {lv: changed(LEVELS[lv]["values"], v) for lv, v in fixed.items()})


def both_corrections(dates):
    print("\n3. Low and medium worlds with both corrections: net score")
    for h in ("low", "medium"):
        both = {**dates[h], **load("recurring_flag", f"{h}_1.0_s{{seed}}.json", 2)}
        cells = "  ".join(f"{name} {net(both, obs)}" for name, obs in {**TARGETS, **TRIMMED}.items())
        print(f"  {h:7} {cells}")
        print(f"          paired calls changed against the opening-date check: {changed(dates[h], both)}")


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    both_corrections(opening_dates())
    recurring_flag()
