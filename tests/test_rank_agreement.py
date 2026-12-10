"""The rank-agreement study: readers in the published formats, the agreement statistics,
the seal, and (with torch) the three steps end to end on small fixtures.

The fixtures are written in each dataset's published layout (Elliptic's three CSVs,
AMLworld's transactions file with its repeated ``Account`` header) with a planted signal,
so a reader that gets a column wrong fails here rather than on the real files.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from graphfaker.domains import fraud
from graphfaker.evaluation import agreement
from graphfaker.evaluation.tasks import (
    ELLIPTIC_LOCAL,
    NodeTask,
    from_fraud_run,
    hardness_profile,
    neighbourhood_features,
    read_elliptic,
    read_ibm_aml,
)

IBM_HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
              "Amount Paid,Payment Currency,Payment Format,Is Laundering")  # fmt: skip


def write_elliptic(directory, n_per_step=12, steps=49, seed=0):
    """Elliptic's layout: features without a header (txId, time step, 165 features),
    classes and edge list with headers. Illicit nodes get a shifted first feature and an
    edge from another illicit node."""
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    rows, classes, edges = [], [], []
    tx = 1000
    for step in range(1, steps + 1):
        ids = []
        for i in range(n_per_step):
            tx += 1
            kind = "1" if i < 3 else ("2" if i < 9 else "unknown")
            feats = rng.normal(size=165)
            if kind == "1":
                feats[0] += 2.0
            rows.append(",".join([str(tx), str(step), *(f"{v:.4f}" for v in feats)]))
            classes.append(f"{tx},{kind}")
            ids.append((tx, kind))
        for (a, _), (b, _) in itertools.pairwise(ids):
            edges.append(f"{a},{b}")
    (directory / "elliptic_txs_features.csv").write_text("\n".join(rows) + "\n")
    (directory / "elliptic_txs_classes.csv").write_text("txId,class\n" + "\n".join(classes) + "\n")
    (directory / "elliptic_txs_edgelist.csv").write_text("txId1,txId2\n" + "\n".join(edges) + "\n")
    return directory


def write_ibm(path, n_accounts=150, n_tx=1500, seed=0):
    """AMLworld's transactions layout. A ring of laundering accounts pays each other in
    round, large wires; everyone else pays at random."""
    rng = np.random.default_rng(seed)
    bad = set(range(15))
    lines = [IBM_HEADER]
    formats = ["ACH", "Cheque", "Credit Card", "Wire", "Cash"]
    for t in range(n_tx):
        minute = t
        stamp = f"2022/09/{1 + minute // 1440:02d} {(minute // 60) % 24:02d}:{minute % 60:02d}"
        if t % 10 == 0:
            a, b = rng.choice(sorted(bad), 2, replace=False)
            amount, fmt, label = 9000 + rng.integers(0, 900), "Wire", 1
        else:
            a, b = rng.integers(15, n_accounts, 2)
            amount, fmt, label = float(rng.lognormal(5, 1)), formats[int(rng.integers(len(formats)))], 0
        bank_a, bank_b = f"{a % 7:03d}", f"{b % 7:03d}"
        lines.append(f"{stamp},{bank_a},{a:08X},{bank_b},{b:08X},{amount:.2f},US Dollar,{amount:.2f},US Dollar,{fmt},{label}")
    path.write_text("\n".join(lines) + "\n")
    return path


# ------------------------------------------------------------------ readers


def test_elliptic_reader_follows_the_published_layout(tmp_path):
    d = write_elliptic(tmp_path / "ell")
    local = read_elliptic(d, "local")
    full = read_elliptic(d, "all")
    assert local.x.shape[1] == ELLIPTIC_LOCAL - 1 and full.x.shape[1] == ELLIPTIC_LOCAL - 1 + 72
    assert local.edge_attr is None
    # Unknowns are in no mask; the split follows time steps and does not overlap.
    for m in local.masks.values():
        assert (local.y[m] >= 0).all()
    assert not (local.masks["train"] & local.masks["test"]).any()
    assert local.summary()["train_positive"] == 26 * 3 and local.summary()["test_positive"] == 15 * 3


def test_elliptic_reader_refuses_the_wrong_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_elliptic(tmp_path)
    d = write_elliptic(tmp_path / "ell")
    (d / "elliptic_txs_features.csv").write_text("1,1,0.5\n")
    with pytest.raises(ValueError, match="167 columns"):
        read_elliptic(d)


def test_ibm_reader_labels_accounts_and_keys_them_by_bank(tmp_path):
    task = read_ibm_aml(write_ibm(tmp_path / "HI-Tiny_Trans.csv"), seed=1)
    assert task.y.sum() == 15, "every account in a laundering transaction, and only those"
    assert task.edge_attr.shape == (1500, 5 + 5)
    assert task.masks["test"].sum() > 0 and task.y[task.masks["test"]].sum() > 0
    small = read_ibm_aml(tmp_path / "HI-Tiny_Trans.csv", seed=1, limit_rows=100)
    assert small.edge_index.shape[1] == 100


def test_a_graphfaker_bank_becomes_the_same_shape():
    run = fraud.generate(scale=0.0005, seed=2, hardness="medium")
    task = from_fraud_run(run, seed=2)
    accounts = run.tables.nodes["Account"].height
    assert task.num_nodes == accounts + run.tables.nodes["Merchant"].height + run.tables.nodes["Counterparty"].height
    assert (task.y[accounts:] == -1).all(), "only accounts are labelled"
    assert task.y[:accounts].sum() == run.truth["accounts"].filter(run.truth["accounts"]["is_fraud"])["account_id"].n_unique()
    assert task.edge_index.shape[1] == sum(run.tables.edges[r].height for r in ("TRANSFERS", "PAYS", "WIRES"))
    assert not any("memo" in n for n in task.edge_feature_names)


def test_neighbourhood_features_count_what_they_say():
    task = NodeTask(
        name="toy", x=np.ones((3, 1), np.float32), feature_names=["one"], y=np.array([0, 1, -1]),
        edge_index=np.array([[0, 0, 1], [1, 2, 2]]), edge_attr=None, edge_feature_names=[],
        masks={k: np.array([True, True, False]) for k in ("train", "val", "test")},
    )  # fmt: skip
    _, names = neighbourhood_features(task)
    assert names[:4] == ["out_degree", "out_partners", "in_degree", "in_partners"]
    profile = hardness_profile(task)
    assert set(profile) == {"own", "neighbourhood"}


# ------------------------------------------------------------------ agreement


def _values(**arms):
    return {a: {"auc": list(v[0]), "cost_ratio": list(v[1])} for a, v in arms.items()}


def test_pairwise_predicts_only_what_the_seeds_separate():
    v = _values(a=([0.9, 0.92], [0.3, 0.35]), b=([0.7, 0.75], [0.8, 0.9]), c=([0.74, 0.8], [0.7, 0.95]))
    auc = agreement.pairwise(v, "auc")
    assert auc == {"a|b": "a", "a|c": "a", "b|c": "tie"}
    cost = agreement.pairwise(v, "cost_ratio")
    assert cost["a|b"] == "a", "lower cost is better"


def test_compare_names_every_verdict():
    predicted = _values(a=([0.9], [0.2]), b=([0.7], [0.9]), c=([0.6], [0.95]))
    observed = _values(a=([0.6], [0.95]), b=([0.7], [0.9]), c=([0.6], [0.97]))
    res = agreement.compare(predicted, observed)["auc"]
    verdicts = {p["pair"]: p["verdict"] for p in res["pairs"]}
    assert verdicts == {"a|b": "disagree", "a|c": "unresolved", "b|c": "agree"}
    assert res["agreement"] == 0.5


def test_kendall_tau():
    assert agreement.kendall_tau(list("abc"), list("abc")) == 1.0
    assert agreement.kendall_tau(list("abc"), list("cba")) == -1.0
    assert agreement.kendall_tau(list("abcd"), list("ab")) == 1.0
    assert agreement.kendall_tau(["a"], ["a"]) is None


def test_a_seal_breaks_when_the_content_changes():
    sealed = agreement.seal({"kind": "predictions", "x": [1, 2]})
    assert agreement.verify_seal(sealed)
    sealed["x"] = [2, 1]
    assert not agreement.verify_seal(sealed)


# ------------------------------------------------------------------ end to end


def test_the_three_steps_end_to_end(tmp_path):
    pytest.importorskip("torch_geometric")
    pytest.importorskip("sklearn")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import rank_agreement_study as study

    cal = tmp_path / "calibration.json"
    study.main(["calibrate", "--scale", "0.0005", "--hardness", "low", "--seeds", "1", "--variants", "sum,sum_ln",
                "--patterns-per-20k", "8", "--epochs", "2", "--hidden", "8", "--threads", "2", "--out", str(cal)])
    calibration = json.loads(cal.read_text())
    assert agreement.verify_seal(calibration)
    arms = set(calibration["summary"]["low"]["values"])
    assert arms == {"paper_graphsage", "paper_edge_gnn_nomemo", "shared_graphsage", "shared_edge_sum", "shared_edge_sum_ln"}

    preds = tmp_path / "predictions.json"
    study.main(["predict", "--scale", "0.0005", "--hardness", "low,high", "--seeds", "1",
                "--patterns-per-20k", "8", "--epochs", "3", "--hidden", "8", "--calibration", str(cal),
                "--threads", "2", "--out", str(preds)])
    sealed = json.loads(preds.read_text())
    assert agreement.verify_seal(sealed) and set(sealed["levels"]) == {"low", "high"}
    assert sealed["calibration"]["sha256"] == calibration["sha256"]
    assert sealed["protocol"]["edge_gnn"] == study.EDGE_GNN
    assert {"graphsage", "edge_gnn", "mlp_nbr"} <= set(sealed["levels"]["low"]["values"])

    ell = write_elliptic(tmp_path / "ell")
    ibm = write_ibm(tmp_path / "HI-Tiny_Trans.csv")
    for name, extra in (("ell", ["--dataset", "elliptic", "--path", str(ell)]),
                        ("ibm", ["--dataset", "ibm_aml", "--path", str(ibm)])):
        study.main(["observe", "--predictions", str(preds), *extra, "--seeds", "1", "--threads", "2",
                    "--out", str(tmp_path / f"{name}.json")])
    obs = json.loads((tmp_path / "ell.json").read_text())
    assert "edge_gnn" not in obs["values"], "Elliptic's edges carry no attributes"
    assert obs["predictions_sha256"] == sealed["sha256"]

    out = tmp_path / "comparison.json"
    study.main(["compare", "--predictions", str(preds), "--observed", str(tmp_path / "ell.json"),
                str(tmp_path / "ibm.json"), "--out", str(out)])
    report = json.loads(out.read_text())
    assert set(report["datasets"]) == {"elliptic_local", "ibm_aml"}
    assert report["datasets"]["ibm_aml"]["matched_hardness"] in {"low", "high"}
    assert (tmp_path / "comparison.md").read_text().count("| auc |") == 4

    # A calibration edited after sealing is refused, and so is a prediction.
    calibration["summary"]["low"]["values"]["shared_edge_sum"]["auc"] = [1.0]
    cal.write_text(json.dumps(calibration))
    with pytest.raises(SystemExit, match="not a sealed calibration"):
        study.main(["predict", "--scale", "0.0005", "--hardness", "low", "--seeds", "1", "--epochs", "1",
                    "--calibration", str(cal), "--threads", "2", "--out", str(tmp_path / "p2.json")])
    sealed["levels"]["low"]["order"]["auc"].reverse()
    preds.write_text(json.dumps(sealed))
    with pytest.raises(SystemExit, match="edited after sealing"):
        study.main(["compare", "--predictions", str(preds), "--observed", str(tmp_path / "ell.json")])
