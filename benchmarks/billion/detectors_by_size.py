"""Do detectors see the same bank at 1M, 10M and 100M accounts?

Rule, written before any run. Same density (10.2 tx/account), hardness medium, seed as given. Accounts split 60/20/20 at
random. Train on at most CAP fraud accounts and 10 honest for each; score every test fraud account (at most 12,000) against 20 honest for each, so AP is comparable.
  1. SAME BUDGET: with the same CAP, each model's mean AUC in the 10M and 100M banks should lie within 0.02 of the 1M bank,
     or within the spread of the 1M runs if that is wider.
  2. SWAP: a model trained on one size should score the other size as well as that size's own model, within 0.02.
  3. PRECISION: the bootstrap interval should narrow as the bank grows.
If 1 or 2 fails, the bank does not scale as claimed, and we say so.
"""

import json
import os
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(os.cpu_count())
CH = ("PAYS", "TRANSFERS", "WIRES")
F1, F2 = 32, 8
def num(s, p):
    return s.str.strip_prefix(p).cast(pl.Int32).to_numpy()


@nb.njit
def fill(ptr, who, other, amt, ts, fl, nbr, A, T, F):
    for i in range(len(who)):
        p = ptr[who[i]]
        ptr[who[i]] += 1
        nbr[p] = other[i]
        A[p] = amt[i]
        T[p] = ts[i]
        F[p] = fl[i]


@nb.njit
def degree(d, who):
    for w in who:
        d[w] += 1


@nb.njit(parallel=True)
def tab(ids, off, nbr, A, T, F, out):
    # account features a careful analyst would build from the graph
    for k in nb.prange(len(ids)):
        a, b = off[ids[k]], off[ids[k] + 1]
        n = b - a
        if n == 0:
            continue
        c = np.zeros(8)
        am = np.zeros(8)
        mx = 0.0
        near = 0
        rnd = 0
        rec = 0
        for p in range(a, b):
            f = F[p] & 7
            v = np.expm1(A[p])
            c[f] += 1
            am[f] += v
            mx = max(mx, A[p])
            near += (v >= 8500) & (v < 10000)
            rnd += abs(v / 100 - np.round(v / 100)) < 1e-4
            rec += (F[p] >> 3) & 1
        o = out[k]
        o[0] = np.log1p(n)
        for j in range(4):
            o[1 + j] = np.log1p(c[j])
            o[5 + j] = np.log1p(am[j])
        o[9] = mx
        o[10] = near / n
        o[11] = rnd / n
        o[12] = rec / n
        i, u = am[3], am[1] + am[2]
        o[13] = min(i, u) / max(i, u, 1e-9)
        o[14] = len(np.unique(nbr[a:b])) / n
        d = np.sort(np.floor(T[a:b]))
        best = 1
        run = 1
        for p in range(1, n):
            run = run + 1 if d[p] == d[p - 1] else 1
            best = max(best, run)
        o[15] = best / n


@nb.njit(parallel=True)
def sample(ids, off, nbr, A, T, F, k, seed, N, E, M):
    for i in nb.prange(len(ids)):
        u = ids[i]
        if u < 0:
            continue
        a = off[u]
        n = off[u + 1] - a
        s = nb.uint64(seed * 1000003 + i * 7919 + 12345)
        for j in range(min(k, n)):
            if n <= k:
                p = a + j
            else:
                s = s * nb.uint64(6364136223846793005) + nb.uint64(1442695040888963407)
                p = a + nb.int64((s >> nb.uint64(33)) % nb.uint64(n))
            N[i, j] = nbr[p]
            M[i, j] = 1
            f = F[p] & 7
            E[i, j, 0] = A[p] / 5 - 1
            E[i, j, 1] = T[p] / 45 - 1
            E[i, j, 2] = (F[p] >> 3) & 1
            E[i, j, 3 + f] = 1


class Bank:
    def __init__(s, d, seed):
        t = time.time()
        d = Path(d)
        man = json.loads((d / "manifest.json").read_text())
        s.nA = man["node_counts"]["Account"]
        ec = man["edge_counts"]
        s.tx = sum(ec[c] for c in CH)
        start = np.datetime64(man["extra"]["fraud"]["period_start"])
        a = pl.read_parquet(d / "nodes/Account.parquet", columns=["account_type", "status", "balance", "opened_at"])
        cols = []
        for c, v in (("account_type", ("checking", "savings", "business", "credit")), ("status", ("active", "dormant", "closed"))):
            cols += [(a[c] == x).to_numpy() for x in v]
        age = (start - a["opened_at"].to_numpy().astype("datetime64[D]")).astype(float)
        s.X = np.column_stack([*cols, (np.log1p(a["balance"].to_numpy().clip(0)) - 8) / 1.5, np.sign(age) * np.log1p(np.abs(age)) / 7]).astype(
            np.float32
        )
        del a, cols, age
        deg = np.zeros(s.nA + 1, np.int64)

        def chunks():
            for ci, c in enumerate(CH):
                f = pq.ParquetFile(d / f"edges/{c}.parquet")
                for g in range(f.num_row_groups):
                    yield ci, f, g

        tgt = ("mer_", "acc_", "cp_")
        for ci, f, g in chunks():
            x = pl.from_arrow(f.read_row_group(g, columns=["source", "target"]))
            degree(deg, num(x["source"], "acc_"))
            if ci == 1:
                degree(deg, num(x["target"], "acc_"))
        s.off = np.concatenate([[0], np.cumsum(deg[:-1])])
        m = int(s.off[-1])
        ptr = s.off[:-1].copy()
        s.nbr = np.empty(m, np.int32)
        s.A = np.empty(m, np.float32)
        s.T = np.empty(m, np.float32)
        s.F = np.empty(m, np.uint8)
        for ci, f, g in chunks():
            x = pl.from_arrow(f.read_row_group(g, columns=["source", "target", "timestamp", "amount", "recurring"]))
            u = num(x["source"], "acc_")
            v = num(x["target"], tgt[ci])
            am = np.log1p(x["amount"].to_numpy()).astype(np.float32)
            ts = ((x["timestamp"].to_numpy() - start) / np.timedelta64(1, "D")).astype(np.float32)
            r = x["recurring"].to_numpy().astype(np.uint8) << 3
            fill(
                ptr, u, v if ci == 1 else np.full(len(u), -2 - ci, np.int32), am, ts, r | np.uint8(ci), s.nbr, s.A, s.T, s.F
            )  # merchants and counterparties: kind only
            if ci == 1:
                fill(ptr, v, u, am, ts, r | np.uint8(3), s.nbr, s.A, s.T, s.F)
        y = np.zeros(s.nA, bool)
        t2 = pl.read_parquet(d / "truth/accounts.parquet").filter(pl.col("is_fraud"))["account_id"].unique()
        y[num(t2, "acc_")] = True
        s.y = y
        rng = np.random.default_rng(seed)
        fr = rng.permutation(np.flatnonzero(y))
        k = len(fr)
        hon = np.flatnonzero(~y)
        hon = rng.permutation(rng.choice(hon, min(len(hon), 2_000_000), replace=False))
        h = len(hon)
        s.fr = np.split(fr, [int(0.6 * k), int(0.8 * k)])
        s.hon = np.split(hon, [int(0.6 * h), int(0.8 * h)])
        print(f"loaded {d.name}: {s.nA:,} accounts {s.tx:,} tx, fraud {k:,}, {time.time() - t:.0f}s", flush=True)

    def draw(s, part, cap, ratio, rng):
        f = rng.permutation(s.fr[part])[:cap]
        i = np.concatenate([f, rng.choice(s.hon[part], min(len(s.hon[part]), ratio * len(f)), replace=False)])
        return i, s.y[i].astype(np.float32)

    def table(s, i, graph):
        if not graph:
            return s.X[i]
        o = np.zeros((len(i), 16))
        tab(i.astype(np.int64), s.off, s.nbr, s.A, s.T, s.F, o)
        return np.hstack([s.X[i], o])

    def node(s, n):
        x = np.zeros((n.size, 12), np.float32)
        q = n.ravel()
        g = q >= 0
        x[g, :9] = s.X[q[g]]
        x[g, 9] = 1
        x[q == -2, 10] = 1
        x[q == -4, 11] = 1
        return x.reshape(*n.shape, 12)

    def batch(s, i, seed):
        B = len(i)
        N = np.full((B, F1), -1, np.int32)
        E = np.zeros((B, F1, 7), np.float32)
        M = np.zeros((B, F1), np.float32)
        sample(i.astype(np.int64), s.off, s.nbr, s.A, s.T, s.F, F1, seed, N, E, M)
        N2 = np.full((B * F1, F2), -1, np.int32)
        E2 = np.zeros((B * F1, F2, 7), np.float32)
        M2 = np.zeros((B * F1, F2), np.float32)
        q = np.where(M.ravel() > 0, N.ravel(), -1).astype(np.int64)
        sample(q, s.off, s.nbr, s.A, s.T, s.F, F2, seed + 1, N2, E2, M2)
        N[M == 0] = -1
        x1 = s.node(N) * M[..., None]
        x2 = s.node(N2) * M2[..., None]
        return [torch.from_numpy(z) for z in (s.node(i), x1, E, M, x2.reshape(B, F1, F2, 12), E2.reshape(B, F1, F2, 7), M2.reshape(B, F1, F2))]


class Net(torch.nn.Module):
    def __init__(s, kind, h=64):
        super().__init__()
        L = torch.nn.Linear
        s.k = kind
        s.e = kind == "gine"
        s.enc = L(12, h)
        s.ed = L(7, h)
        def mk():
            return torch.nn.Sequential(L(2 * h, h), torch.nn.LayerNorm(h), torch.nn.ReLU())
        s.u1, s.u2 = mk(), mk()
        s.out = torch.nn.Sequential(L(h, h), torch.nn.ReLU(), L(h, 1))

    def agg(s, x, e, m):
        z = x + s.ed(e) if s.e else x
        z = torch.relu(z) * m[..., None]
        z = z.sum(-2)
        return z / m.sum(-1, keepdim=True).clamp(min=1) if s.k == "sage" else z

    def forward(s, b):
        x0, x1, e1, m1, x2, e2, m2 = b
        h1 = s.u1(torch.cat([s.enc(x1), s.agg(s.enc(x2), e2, m2)], -1))
        return s.out(s.u2(torch.cat([s.enc(x0), s.agg(h1, e1, m1)], -1))).squeeze(-1)


def gnn_scores(net, b, i):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(b.batch(i[k : k + 2048], 99)) for k in range(0, len(i), 2048)]).numpy()


def train(kind, b, tr, va, seed):
    torch.manual_seed(seed)
    net = Net(kind)
    opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-5)
    rng = np.random.default_rng(seed)
    i, y = tr
    best = (-1, None)
    bad = 0
    steps = 0
    vi, vy = va
    for _ep in range(60):
        net.train()
        p = rng.permutation(len(i))
        for k in range(0, len(p), 512):
            q = p[k : k + 512]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(b.batch(i[q], int(rng.integers(1 << 30)))), torch.from_numpy(y[q]), pos_weight=torch.tensor(5.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
        a = roc_auc_score(vy, gnn_scores(net, b, vi))
        if a > best[0] + 5e-4:
            best = (a, {k: v.clone() for k, v in net.state_dict().items()})
            bad = 0
        else:
            bad += 1
        if bad >= 6 or steps > 4000:
            break
    net.load_state_dict(best[1])
    return net


def fit(m, b, cap, seed):
    rng = np.random.default_rng(seed)
    tr = b.draw(0, cap, 10, rng)
    va = b.draw(1, min(cap, 2000), 10, rng)
    if m in ("sage", "gin", "gine"):
        net = train(m, b, tr, va, seed)
        return lambda B, i: gnn_scores(net, B, i)
    g = m.endswith("_nbr")
    c = (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        if m.startswith("log")
        else HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, early_stopping=False, random_state=seed
        )
    )
    c.fit(b.table(tr[0], g), tr[1])
    return lambda B, i: c.predict_proba(B.table(i, g))[:, 1]


def score(f, B, seed):
    i, y = B.draw(2, 12000, 20, np.random.default_rng(1000 + seed))
    p = f(B, i)
    r = np.random.default_rng(0)
    a = roc_auc_score(y, p)
    P, N = p[y > 0], p[y == 0]
    bs = []
    for _ in range(100):
        q = np.concatenate([r.choice(P, len(P)), r.choice(N, len(N))])
        bs.append(roc_auc_score(np.r_[np.ones(len(P)), np.zeros(len(N))], q))
    return {
        "auc": round(float(a), 4),
        "lo": round(float(np.percentile(bs, 2.5)), 4),
        "hi": round(float(np.percentile(bs, 97.5)), 4),
        "ap": round(float(average_precision_score(y, p)), 4),
        "pos": int(y.sum()),
    }


if __name__ == "__main__":
    out = open(sys.argv[1], "a")
    small = sys.argv[2].split(",")
    large = sys.argv[3:]
    M = ("logistic", "boost", "log_nbr", "boost_nbr", "sage", "gin", "gine")

    def rec(**k):
        out.write(json.dumps(k) + "\n")
        out.flush()
        print(k, flush=True)

    for s, d in enumerate(small, 1):
        b = Bank(d, s)
        for m in M:
            t = time.time()
            f = fit(m, b, 300, s)
            rec(train="1M", test="1M", cap=300, model=m, seed=s, s=round(time.time() - t), **score(f, b, s))
    banks = {n: Bank(d, 1) for n, d in (("10M", large[0]), ("100M", large[1])) if Path(d).exists()}
    for cap in (300, 3000, 30000):
        for s in (1, 2, 3):
            for m in M:
                for n, b in banks.items():
                    if len(b.fr[0]) < cap * 0.9:
                        continue
                    t = time.time()
                    f = fit(m, b, cap, s)
                    for n2, b2 in banks.items():
                        if n2 == n or cap == 3000:
                            rec(train=n, test=n2, cap=cap, model=m, seed=s, s=round(time.time() - t), **score(f, b2, s))
    print("ALL_DONE")
