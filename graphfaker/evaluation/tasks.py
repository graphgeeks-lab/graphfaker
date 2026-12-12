"""One node-classification task format for synthetic and public labelled graphs.

A claim that synthetic worlds order detection methods the way real data does can only be
tested if every method sees every dataset the same way. :class:`NodeTask` is that common
shape: a homogeneous directed graph of money endpoints, own features per node, optional edge
attributes, a label that may be unknown, and train/validation/test masks. Three readers fill
it:

* :func:`from_fraud_run`: a GraphFaker bank. Accounts, merchants and counterparties become
  nodes, and transfers, card payments and wires become edges, because in the public data
  a merchant is just another account. Only accounts carry labels. The memo is left out, as
  in the paper's edge-GNN arm.
* :func:`read_ibm_aml`: IBM's AMLworld transactions file (``HI-Small_Trans.csv`` and the
  rest). An account is positive if it sent or received any laundering transaction, the
  same definition as a GraphFaker account in a pattern. AMLworld is itself *simulated*, so
  agreement with it is agreement with another generator, not with reality.
* :func:`read_elliptic`: the Elliptic Bitcoin dataset. Transactions are the nodes, payment
  flows the edges, ``illicit`` the positive class and ``unknown`` unlabelled. The edges carry
  no attributes. ``features="local"`` keeps the 94 local columns; ``"all"`` adds the 72
  neighbourhood aggregates, which is why feature-only models are strong on it in the
  literature and why the study runs both.

Nothing here needs torch. The files are the ones each dataset's publisher distributes; this
module reads them from wherever you put them and downloads nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from graphfaker.backends.tables import ID, SOURCE, TARGET

DEFAULT_SPLIT = (0.6, 0.2, 0.2)


@dataclass
class NodeTask:
    name: str
    #: Own features per node, standardised.
    x: np.ndarray
    feature_names: list[str]
    #: 1 positive, 0 negative, -1 unknown (never in a mask).
    y: np.ndarray
    #: 2 x m, source row then target row.
    edge_index: np.ndarray
    edge_attr: np.ndarray | None
    edge_feature_names: list[str]
    masks: dict[str, np.ndarray]
    #: How the labels and the split were made, for the results file.
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    def summary(self) -> dict:
        labelled = self.y >= 0
        return {
            "name": self.name,
            "nodes": self.num_nodes,
            "edges": int(self.edge_index.shape[1]),
            "labelled": int(labelled.sum()),
            "positive": int((self.y == 1).sum()),
            "prevalence": round(float((self.y == 1).sum() / max(1, labelled.sum())), 5),
            "own_features": int(self.x.shape[1]),
            "edge_features": 0 if self.edge_attr is None else int(self.edge_attr.shape[1]),
            **{f"{k}_positive": int((self.y[m] == 1).sum()) for k, m in self.masks.items()},
        }


# ------------------------------------------------------------------ helpers


def standardize(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return a.astype(np.float32)
    sd = a.std(axis=0)
    return ((a - a.mean(axis=0)) / np.where(sd > 0, sd, 1.0)).astype(np.float32)


def stratified_masks(y: np.ndarray, seed: int, split=DEFAULT_SPLIT) -> dict[str, np.ndarray]:
    """Train/validation/test over labelled nodes, each class divided in the same
    proportions, so a rare positive class is in every part."""
    rng = np.random.default_rng(seed)
    masks = {k: np.zeros(len(y), dtype=bool) for k in ("train", "val", "test")}
    for value in (0, 1):
        index = np.flatnonzero(y == value)
        rng.shuffle(index)
        a = round(len(index) * split[0])
        b = a + round(len(index) * split[1])
        masks["train"][index[:a]] = True
        masks["val"][index[a:b]] = True
        masks["test"][index[b:]] = True
    return masks


def _one_hot(values: list[str], top: int | None = None) -> tuple[np.ndarray, list[str]]:
    series = pl.Series(values)
    counts = series.value_counts(sort=True)
    levels = counts[counts.columns[0]].to_list()
    if top is not None and len(levels) > top:
        levels = levels[:top]
    index = {v: i for i, v in enumerate(levels)}
    out = np.zeros((len(values), len(levels) + (1 if top is not None else 0)), dtype=np.float32)
    for row, v in enumerate(values):
        # Without ``top`` every value has a column; with it, the rest share "other".
        out[row, index.get(v, len(levels))] = 1.0
    names = [str(v) for v in levels] + (["other"] if top is not None else [])
    return out, names


# ------------------------------------------------------------------ GraphFaker


def from_fraud_run(run, seed: int, split=DEFAULT_SPLIT) -> NodeTask:
    """A GraphFaker bank as a homogeneous money graph, labelled on accounts."""
    from graphfaker.sinks.pyg import arrays

    graph = arrays(run.tables, run.truth, seed=seed)
    acc = graph.nodes["Account"]
    account_ids = [str(i) for i in acc.ids]
    others = [label for label in ("Merchant", "Counterparty") if label in run.tables.nodes]
    other_ids = [str(i) for label in others for i in run.tables.nodes[label][ID].to_list()]
    ids = account_ids + other_ids
    index = {v: i for i, v in enumerate(ids)}
    n_acc, n = len(account_ids), len(ids)

    # Own features: the account's, zero elsewhere, and which kind of endpoint a node is.
    kinds = ["Account"] * n_acc + [label for label in others for _ in range(run.tables.nodes[label].height)]
    kind_x, kind_names = _one_hot(kinds)
    x = np.zeros((n, acc.x.shape[1]), dtype=np.float32)
    x[:n_acc] = acc.x
    x = np.hstack([x, kind_x])

    y = np.full(n, -1, dtype=np.int64)
    y[:n_acc] = acc.y.astype(np.int64)

    sources, targets, attrs = [], [], []
    channels = [rel for rel in ("TRANSFERS", "PAYS", "WIRES") if rel in run.tables.edges]
    start = None
    for rel in channels:
        f = run.tables.edges[rel]
        ts = f["timestamp"].cast(pl.Datetime("us")).to_numpy().astype("datetime64[s]").astype(np.int64)
        start = ts.min() if start is None else min(start, ts.min())
    for c, rel in enumerate(channels):
        f = run.tables.edges[rel]
        sources.append(np.array([index[s] for s in f[SOURCE].to_list()], dtype=np.int64))
        targets.append(np.array([index[t] for t in f[TARGET].to_list()], dtype=np.int64))
        ts = f["timestamp"].cast(pl.Datetime("us")).to_numpy().astype("datetime64[s]").astype(np.int64)
        channel = np.zeros((f.height, len(channels)), dtype=np.float64)
        channel[:, c] = 1.0
        attrs.append(np.column_stack([
            np.log1p(f["amount"].to_numpy().astype(np.float64)),
            (ts - start) / 86_400.0,
            f["recurring"].cast(pl.Float64).to_numpy(),
            channel,
        ]))  # fmt: skip
    edge_index = np.vstack([np.concatenate(sources), np.concatenate(targets)])
    edge_attr = standardize(np.vstack(attrs))
    masks = {"train": np.zeros(n, bool), "val": np.zeros(n, bool), "test": np.zeros(n, bool)}
    for k in masks:
        masks[k][:n_acc] = acc.masks[f"{k}_mask"]
    cfg = run.manifest.extra.get("fraud", {})
    return NodeTask(
        name=f"graphfaker_{cfg.get('hardness', 'unknown')}",
        x=x,
        feature_names=list(acc.feature_names) + [f"kind={k}" for k in kind_names],
        y=y,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_feature_names=["log_amount", "days", "recurring", *[f"channel={c}" for c in channels]],
        masks=masks,
        notes={
            "labels": "accounts in a laundering pattern (truth/accounts.parquet); merchants and counterparties unlabelled",
            "split": f"stratified {split}, seed {seed}, the PyG sink's split",
            "edges": "TRANSFERS, PAYS and WIRES, memo excluded",
        },
    )


# ------------------------------------------------------------------ IBM AML

IBM_COLUMNS = [
    "timestamp", "from_bank", "from_account", "to_bank", "to_account", "amount_received",
    "receiving_currency", "amount_paid", "payment_currency", "payment_format", "is_laundering",
]  # fmt: skip


def read_ibm_aml(path: str | Path, seed: int, split=DEFAULT_SPLIT, limit_rows: int | None = None, top_banks: int = 30) -> NodeTask:
    """An AMLworld transactions file as an account graph.

    ``limit_rows`` keeps the earliest rows, a time window, for a smoke run: the full
    HI-Small file is about five million transactions and a full-batch GNN on it needs memory.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: expected an AMLworld transactions CSV such as HI-Small_Trans.csv")
    frame = pl.read_csv(path, has_header=True, new_columns=IBM_COLUMNS, infer_schema_length=0)
    if frame.width != len(IBM_COLUMNS):
        raise ValueError(f"{path}: expected {len(IBM_COLUMNS)} columns in AMLworld order, found {frame.width}")
    frame = frame.with_columns(
        pl.col("timestamp").str.strptime(pl.Datetime, "%Y/%m/%d %H:%M"),
        pl.col("amount_paid").cast(pl.Float64),
        pl.col("amount_received").cast(pl.Float64),
        pl.col("is_laundering").cast(pl.Int64),
        (pl.col("from_bank") + "|" + pl.col("from_account")).alias("src"),
        (pl.col("to_bank") + "|" + pl.col("to_account")).alias("dst"),
    ).sort("timestamp", maintain_order=True)
    if limit_rows:
        frame = frame.head(limit_rows)

    ids = pl.concat([frame["src"], frame["dst"]]).unique(maintain_order=True).to_list()
    index = {v: i for i, v in enumerate(ids)}
    src = np.array([index[v] for v in frame["src"].to_list()], dtype=np.int64)
    dst = np.array([index[v] for v in frame["dst"].to_list()], dtype=np.int64)

    y = np.zeros(len(ids), dtype=np.int64)
    bad = frame["is_laundering"].to_numpy() == 1
    y[src[bad]] = 1
    y[dst[bad]] = 1

    # Own features: the account's bank, the only attribute the file gives an account.
    bank = [v.split("|", 1)[0] for v in ids]
    x, bank_names = _one_hot(bank, top=top_banks)

    days = (frame["timestamp"].dt.epoch("s").to_numpy() - frame["timestamp"].dt.epoch("s").min()) / 86_400.0
    fmt_x, fmt_names = _one_hot(frame["payment_format"].to_list())
    edge_attr = standardize(np.column_stack([
        np.log1p(frame["amount_paid"].to_numpy()),
        np.log1p(frame["amount_received"].to_numpy()),
        days,
        (frame["payment_currency"] != frame["receiving_currency"]).cast(pl.Float64).to_numpy(),
        (frame["from_bank"] != frame["to_bank"]).cast(pl.Float64).to_numpy(),
        fmt_x,
    ]))  # fmt: skip
    # Named after the file (HI-Small_Trans.csv -> ibm_aml_hi_small), so HI and LI runs
    # are told apart. Round 1's sealed observation predates this and is named "ibm_aml".
    stem = path.stem.lower().removesuffix("_trans").replace("-", "_")
    return NodeTask(
        name=f"ibm_aml_{stem}",
        x=standardize(x),
        feature_names=[f"bank={b}" for b in bank_names],
        y=y,
        edge_index=np.vstack([src, dst]),
        edge_attr=edge_attr,
        edge_feature_names=["log_amount_paid", "log_amount_received", "days", "cross_currency", "cross_bank",
                            *[f"format={f}" for f in fmt_names]],
        masks=stratified_masks(y, seed, split),
        notes={
            "file": path.name,
            "labels": "an account is positive if it sent or received any laundering transaction",
            "split": f"stratified {split}, seed {seed}",
            "rows": str(frame.height) + (f" (first {limit_rows} by time)" if limit_rows else ""),
            "caveat": "AMLworld is simulated: agreement with it is agreement with another generator",
        },
    )


# ------------------------------------------------------------------ Elliptic

ELLIPTIC_LOCAL = 94  # time step plus 93 local features; the remaining 72 are neighbourhood aggregates
ELLIPTIC_TRAIN_STEPS = (1, 26)
ELLIPTIC_VAL_STEPS = (27, 34)
ELLIPTIC_TEST_STEPS = (35, 49)


def read_elliptic(directory: str | Path, features: str = "local") -> NodeTask:
    """The Elliptic dataset, split by time step as in Weber et al. (2019): steps 1-34 for
    training (27-34 held out here for validation) and 35-49 for test. The split is fixed,
    so seeds vary only the models."""
    if features not in ("local", "all"):
        raise ValueError("features is 'local' or 'all'")
    d = Path(directory)
    files = {k: d / f"elliptic_txs_{k}.csv" for k in ("features", "classes", "edgelist")}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Elliptic files not found: {', '.join(missing)}")
    feats = pl.read_csv(files["features"], has_header=False)
    if feats.width != 1 + ELLIPTIC_LOCAL + 72:
        raise ValueError(f"{files['features']}: expected 167 columns (txId, 166 features), found {feats.width}")
    tx = feats[:, 0].cast(pl.String).to_list()
    index = {v: i for i, v in enumerate(tx)}
    step = feats[:, 1].to_numpy().astype(np.int64)
    width = ELLIPTIC_LOCAL if features == "local" else ELLIPTIC_LOCAL + 72
    # The time step defines the split; as a feature it would only say which part a node is in.
    x = feats[:, 2 : 1 + width].to_numpy().astype(np.float64)
    names = [f"local_{i}" for i in range(1, ELLIPTIC_LOCAL)] + (
        [f"aggregate_{i}" for i in range(1, 73)] if features == "all" else []
    )

    classes = pl.read_csv(files["classes"], infer_schema_length=0)
    label = {"1": 1, "2": 0, "unknown": -1}
    y = np.full(len(tx), -1, dtype=np.int64)
    for t, c in zip(classes[classes.columns[0]].to_list(), classes[classes.columns[1]].to_list(), strict=True):
        if t in index:
            y[index[t]] = label[str(c)]

    edges = pl.read_csv(files["edgelist"], infer_schema_length=0)
    a = np.array([index[v] for v in edges[edges.columns[0]].to_list()], dtype=np.int64)
    b = np.array([index[v] for v in edges[edges.columns[1]].to_list()], dtype=np.int64)

    labelled = y >= 0
    masks = {
        "train": labelled & (step >= ELLIPTIC_TRAIN_STEPS[0]) & (step <= ELLIPTIC_TRAIN_STEPS[1]),
        "val": labelled & (step >= ELLIPTIC_VAL_STEPS[0]) & (step <= ELLIPTIC_VAL_STEPS[1]),
        "test": labelled & (step >= ELLIPTIC_TEST_STEPS[0]) & (step <= ELLIPTIC_TEST_STEPS[1]),
    }
    return NodeTask(
        name=f"elliptic_{features}",
        x=standardize(x),
        feature_names=names,
        y=y,
        edge_index=np.vstack([a, b]),
        edge_attr=None,
        edge_feature_names=[],
        masks=masks,
        notes={
            "labels": "illicit = 1, licit = 0, unknown unlabelled",
            "split": f"time steps {ELLIPTIC_TRAIN_STEPS} train, {ELLIPTIC_VAL_STEPS} val, {ELLIPTIC_TEST_STEPS} test",
            "features": features,
            "caveat": "labels are heuristic; models are known to fail after the dark-market shutdown (step 43)",
        },
    )


# ------------------------------------------------------------------ neighbourhood features


def neighbourhood_features(task: NodeTask) -> tuple[np.ndarray, list[str]]:
    """The same hand-built neighbourhood summary on every dataset.

    In and out degree, distinct partners, the mean of the neighbours' own features, and,
    where edges have attributes, the in and out mean and maximum of the first one (the
    amount). This is the arm that compares like with like: Elliptic's ``all`` features
    already contain aggregates of this kind, GraphFaker's account features do not.
    """
    n = task.num_nodes
    src, dst = task.edge_index
    cols, names = [], []
    for direction, a, b in (("out", src, dst), ("in", dst, src)):
        deg = np.bincount(a, minlength=n).astype(np.float64)
        pairs = np.unique(np.stack([a, b], axis=1), axis=0) if len(a) else np.empty((0, 2), np.int64)
        partners = np.bincount(pairs[:, 0], minlength=n).astype(np.float64) if len(pairs) else np.zeros(n)
        cols += [np.log1p(deg), np.log1p(partners)]
        names += [f"{direction}_degree", f"{direction}_partners"]
        if task.edge_attr is not None and task.edge_attr.shape[1]:
            amount = task.edge_attr[:, 0].astype(np.float64)
            total = np.bincount(a, weights=amount, minlength=n)
            peak = np.full(n, -np.inf)
            np.maximum.at(peak, a, amount)
            peak[~np.isfinite(peak)] = 0.0
            cols += [total / np.maximum(deg, 1), peak]
            names += [f"{direction}_mean_{task.edge_feature_names[0]}", f"{direction}_max_{task.edge_feature_names[0]}"]
    # Mean of neighbours' own features, both directions together.
    both_a = np.concatenate([src, dst])
    both_b = np.concatenate([dst, src])
    deg = np.bincount(both_a, minlength=n).astype(np.float64)
    mean = np.zeros_like(task.x, dtype=np.float64)
    np.add.at(mean, both_a, task.x[both_b])
    mean /= np.maximum(deg, 1)[:, None]
    cols.append(mean)
    names += [f"nbr_mean_{f}" for f in task.feature_names]
    return standardize(np.column_stack(cols)), names


def best_single_feature_auc(x: np.ndarray, y: np.ndarray) -> float:
    """The best AUC any one column reaches alone, either direction: the hardness measure
    the fraud pack reports, applied to any dataset."""
    best = 0.5
    for j in range(x.shape[1]):
        a = auc(x[:, j], y)
        if a is not None:
            best = max(best, a, 1 - a)
    return float(best)


def auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """ROC AUC by ranks with ties averaged; ``None`` when one class is absent."""
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = pl.Series(np.asarray(scores, dtype=np.float64)).rank("average").to_numpy()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def hardness_profile(task: NodeTask) -> dict[str, float]:
    """Best single-feature AUC on own features and on neighbourhood features, over the
    labelled training and validation nodes."""
    use = (task.masks["train"] | task.masks["val"]) & (task.y >= 0)
    nbr, _ = neighbourhood_features(task)
    return {
        "own": round(best_single_feature_auc(task.x[use], task.y[use]), 4),
        "neighbourhood": round(best_single_feature_auc(nbr[use], task.y[use]), 4),
    }
