"""Read every row of a fraud bank written by GraphFaker and check it, a row group at a time.

Usage: python check_bank.py <bank directory>. Prints one line of JSON: counts, structure, single-feature AUCs
and a list of problems ("none" when there are none). Memory stays small at any size: ids are checked by
count, sum and sum of squares (with each file in increasing order, a gap or a repeat changes them), and
planted transactions are found by searching a sorted list. It checked 10,010,077,938 rows in about an hour
in 9 GB.
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from graphfaker.domains.fraud.hardness import auc, gini

d = Path(sys.argv[1])
man = json.loads((d / "manifest.json").read_text())
nA = man["node_counts"]["Account"]
nM = man["node_counts"]["Merchant"]
nC = man["node_counts"]["Counterparty"]
ch = ("PAYS", "TRANSFERS", "WIRES")
tot = sum(man["edge_counts"][c] for c in ch)
R = {"accounts": nA, "tx": tot}
bad = []
T = {k: pl.read_parquet(d / f"truth/{k}.parquet") for k in ("accounts", "transactions", "patterns")}


def num(s, p):
    return s.str.strip_prefix(p).cast(pl.Int64).to_numpy()


planted_ids = np.sort(num(T["transactions"]["tx_id"], "tx_"))
id_sum = 0
id_sq = 0.0
id_n = 0
out = np.zeros(nA, np.int64)
inn = np.zeros(nA, np.int64)
mx = np.zeros(nA)
amt_out = np.zeros(nA)
merch = np.zeros(nM, np.int64)
acc = pl.read_parquet(d / "nodes/Account.parquet", columns=["id", "region", "opened_at", "status"])
region = acc["region"].to_numpy().astype(np.int8)
assert (num(acc["id"], "acc_") == np.arange(nA)).all()
opened = acc["opened_at"].to_numpy().astype("datetime64[D]")
rec = wk = night = 0
days = np.zeros(man["extra"]["fraud"]["period_days"] + 2, np.int64)
start = np.datetime64(man["extra"]["fraud"]["period_start"])
samp = []
pairs = []
same = 0
salary = np.zeros(32, np.int64)
pl_rows = []
early = 0
for c in ch:
    f = pq.ParquetFile(d / f"edges/{c}.parquet")
    last = None
    lastid = -1
    pos = 0
    h = man["edge_counts"][c]
    npl = 0
    tail = 0
    k = 0
    tn = None
    for g in range(f.num_row_groups):
        if g % 500 == 0:
            print(c, g, f.num_row_groups, flush=True, file=sys.stderr)
        x = pl.from_arrow(f.read_row_group(g))
        s = num(x["source"], "acc_")
        t = num(x["target"], {"PAYS": "mer_", "TRANSFERS": "acc_", "WIRES": "cp_"}[c])
        i = num(x["tx_id"], "tx_")
        ts = x["timestamp"].to_numpy().astype("datetime64[us]")
        a = x["amount"].to_numpy()
        if (np.diff(i) <= 0).any() or i[0] <= lastid:
            bad.append(c + " ids not increasing")
        if (np.diff(ts.astype(np.int64)) < 0).any() or (last is not None and ts[0] < last):
            bad.append(c + " time order")
        last, lastid = ts[-1], i[-1]
        id_n += len(i)
        id_sum += int(i.sum())
        id_sq += float((i.astype(np.float64) ** 2).sum())
        np.add.at(out, s, 1)
        np.add.at(amt_out, s, a)
        np.maximum.at(mx, s, a)
        dd = ts.astype("datetime64[D]")
        early += int((dd < opened[s]).sum())
        if c == "PAYS":
            merch += np.bincount(t, minlength=nM)
        if c == "TRANSFERS":
            np.add.at(inn, t, 1)
            same += int((region[s] == region[t]).sum())
            q = s % max(1, nA // 20000) == 0
            pairs.append(s[q] * nA + t[q])
            early += int((dd < opened[t]).sum())
            sal = (x["memo"] == "salary").to_numpy()
            salary += np.bincount(np.array((dd[sal] - dd[sal].astype("datetime64[M]")).astype(int)) + 1, minlength=32)
        rr = x["recurring"].to_numpy()
        rec += int(rr.sum())
        w = (dd.astype(int) + 3) % 7
        wk += int((w >= 5).sum())
        hr = (ts - dd).astype(np.int64) // 3_600_000_000
        night += int((hr < 6).sum())
        days += np.bincount((dd - start).astype(int), minlength=len(days))[: len(days)]
        samp.append(a[:: max(1, tot // 2_000_000)].copy())
        m = np.isin(i, planted_ids, assume_unique=True)
        if m.any():
            # Copied out: a filtered text column still holds the whole row group's text.
            keep = x.filter(pl.Series(m))
            pl_rows.append(
                pl.DataFrame(
                    {
                        "source": keep["source"].to_list(),
                        "target": keep["target"].to_list(),
                        "tx_id": keep["tx_id"].to_list(),
                        "c": c,
                        "pos": (np.flatnonzero(m) + pos) / h,
                    }
                )
            )
        pos += x.height
    if pos != h:
        bad.append(c + " count")
if id_n != tot or id_sum != tot * (tot - 1) // 2 or abs(id_sq - (tot - 1) * tot * (2 * tot - 1) / 6) > 1e-9 * id_sq:
    bad.append("ids are not exactly 0..n-1")
if early:
    bad.append(f"{early} before opening")
P = pl.concat(pl_rows)
J = P.join(T["transactions"], on="tx_id", how="inner")
if J.height != T["transactions"].height:
    bad.append("planted tx missing")
mem = T["accounts"].select("account_id", "pattern_id").unique().with_columns(pl.lit(True).alias("in"))
j = (
    J.join(mem, left_on=["source", "pattern_id"], right_on=["account_id", "pattern_id"], how="left")
    .rename({"in": "s_in"})
    .join(mem, left_on=["target", "pattern_id"], right_on=["account_id", "pattern_id"], how="left")
)
R["planted tx with sender or receiver in its pattern"] = round(float((j["s_in"].fill_null(False) | j["in"].fill_null(False)).mean()), 4)
n_per = J.group_by("pattern_id").len().join(T["patterns"], on="pattern_id")
R["patterns"] = T["patterns"].height
R["patterns with every tx present"] = int((n_per["len"] == n_per["n_transactions"]).sum())
R["typologies"] = T["patterns"].filter(pl.col("is_fraud"))["typology"].n_unique()
R["avg accounts per fraud pattern"] = round(float(T["patterns"].filter(pl.col("is_fraud"))["n_accounts"].mean()), 2)
R["fraud accounts %"] = round(100 * T["accounts"].filter(pl.col("is_fraud"))["account_id"].n_unique() / nA, 4)
R["planted mean position in file"] = round(float(P["pos"].mean()), 3)
tc = out + inn
R["tx/account median"] = float(np.median(tc))
R["tx/account p99÷median"] = round(float(np.percentile(tc, 99) / max(1, np.median(tc))), 2)
R["activity gini"] = round(gini(tc), 3)
R["merchant gini"] = round(gini(merch), 3)
R["top 1% merchants share"] = round(float(np.sort(merch)[-max(1, nM // 100) :].sum() / merch.sum()), 3)
R["transfer indegree gini"] = round(gini(inn), 3)
u, cn = np.unique(np.concatenate(pairs), return_counts=True)
R["repeat partner share"] = round(float(cn[cn > 1].sum() / cn.sum()), 3)
R["same region share"] = round(same / man["edge_counts"]["TRANSFERS"], 3)
R["recurring share"] = round(rec / tot, 3)
R["weekend share"] = round(wk / tot, 3)
R["night share"] = round(night / tot, 3)
R["salary on 25-28,1 %"] = round(100 * (salary[25:29].sum() + salary[1]) / salary.sum(), 1)
a = np.concatenate(samp)
R["amount median"] = round(float(np.median(a)), 1)
R["amount p99"] = round(float(np.percentile(a, 99)), 0)
R["channel mix"] = [round(man["edge_counts"][c] / tot, 3) for c in ch]
fr = np.zeros(nA, bool)
fr[num(T["accounts"].filter(pl.col("is_fraud"))["account_id"], "acc_")] = True
for n, v in (("tx count", tc), ("received", inn), ("largest amount", mx), ("total sent", amt_out)):
    R["AUC " + n] = round(auc(v.astype(float), fr), 3)
late = opened >= start
R["late openings that are fraud %"] = round(100 * fr[late].mean(), 2)
cust = pl.read_parquet(d / "nodes/Customer.parquet", columns=["id", "phone", "street", "city"])
g = pl.read_parquet(d / "nodes/Account.parquet", columns=["customer"])["customer"].gather(np.flatnonzero(fr)).unique()
gi = np.zeros(cust.height, bool)
gi[num(g, "cust_")] = True
sh = cust.select(pl.col("phone").hash().is_duplicated().alias("p"), pl.struct("street", "city").hash().is_duplicated().alias("a"))
for k, n in (("p", "shared phone"), ("a", "shared address")):
    m = sh[k].to_numpy()
    R[f"{n} that are fraud %"] = round(100 * gi[m].mean(), 2)
    R[f"{n} customers %"] = round(100 * m.mean(), 1)
R["problems"] = bad or "none"
print(json.dumps(R))
