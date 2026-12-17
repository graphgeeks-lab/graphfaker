"""Does the bank give its fraud away by accident?

The hardness report measures signals a detector is meant to find: amounts, timing, degree.
This one measures what it should never find: traces of how the bank was built. Planted rows at
the end of a file, a trait no honest customer has, a word only lookalikes use. A detector that
learns one of these scores well and has learned nothing about laundering.

Each rule flags some rows or customers and reports the share that were planted. A rule that is
mostly planted is a giveaway. Shares a detector can earn honestly (new accounts carry more
fraud than old ones) stay well below that.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from graphfaker.engine import GraphRun

#: A rule is a giveaway when more than this share of what it flags was planted.
MAX_SHARE = 0.5
#: Rules that flag fewer than this are too small to judge.
MIN_FLAGGED = 5

_CHANNELS = ("PAYS", "TRANSFERS", "WIRES")


@dataclass
class GiveawayReport:
    #: rule, planted_as (fraud or lookalike), flagged, planted, share
    rules: pl.DataFrame

    @property
    def giveaways(self) -> pl.DataFrame:
        """The rules that mostly flag planted rows or customers."""
        return self.rules.filter((pl.col("flagged") >= MIN_FLAGGED) & (pl.col("share") > MAX_SHARE))

    def summary(self) -> str:
        found = self.giveaways
        lines = [f"giveaway report: {found.height} of {self.rules.height} rules mostly flag planted data", ""]
        lines.append(f"{'rule':<46}{'planted as':<12}{'flagged':>9}{'planted':>9}{'share':>8}")
        for row in self.rules.sort("share", descending=True).head(8).iter_rows(named=True):
            lines.append(
                f"{row['rule']:<46}{row['planted_as']:<12}{row['flagged']:>9}{row['planted']:>9}{row['share']:>8.2f}"
            )
        return "\n".join(lines)


def giveaway_report(run: GraphRun) -> GiveawayReport:
    """Try the rules that would expose how the bank was built. Needs ``run.truth``."""
    rows: list[dict] = []

    def add(rule: str, planted_as: str, flagged: int, planted: int) -> None:
        rows.append({"rule": rule, "planted_as": planted_as, "flagged": flagged, "planted": planted,
                     "share": planted / flagged if flagged else 0.0})  # fmt: skip

    edges, nodes = run.tables.edges, run.tables.nodes
    labels = run.truth["transactions"].select("tx_id", "is_fraud")

    # Where a row sits in its file, and what its memo says.
    memos = []
    for channel in _CHANNELS:
        frame = edges[channel].select("tx_id", "memo", "recurring").join(
            labels, on="tx_id", how="left", maintain_order="left"
        )
        planted = frame["is_fraud"].is_not_null()
        n = int(planted.sum())
        add(f"last {n} rows of {channel}", "either", n, int(planted.tail(n).sum()) if n else 0)
        memos.append(frame.with_columns(pl.lit(channel).alias("channel")))
    by_memo = pl.concat(memos).group_by("channel", "memo", "recurring").agg(
        pl.len().alias("flagged"),
        pl.col("is_fraud").fill_null(False).sum().alias("fraud"),
        (~pl.col("is_fraud")).fill_null(False).sum().alias("lookalike"),
    ).sort("channel", "memo", "recurring")
    for row in by_memo.iter_rows(named=True):
        rule = f"{row['channel']} memo {row['memo']!r}" + (", recurring" if row["recurring"] else "")
        for kind in ("fraud", "lookalike"):
            add(rule, kind, row["flagged"], row[kind])

    # What an account, its owner and their devices look like.
    accounts = nodes["Account"].select("id", "customer", "opened_at")
    members = run.truth["accounts"].filter(pl.col("is_fraud"))["account_id"].unique()
    fraud_accounts = accounts.filter(pl.col("id").is_in(members.implode()))
    guilty = fraud_accounts["customer"].unique()
    start = pl.lit(run.manifest.extra["fraud"]["period_start"]).str.to_date()
    late = accounts.filter(pl.col("opened_at") >= start)
    add("account opened during the period", "fraud", late.height, int(late["id"].is_in(members.implode()).sum()))

    customers = nodes["Customer"].select("id", "phone", "street", "city")
    uses = edges["USES"].with_columns(pl.col("source").n_unique().over("target").alias("users"))
    traits = {
        "customer shares a phone": customers.filter(pl.len().over("phone") > 1)["id"],
        "customer shares an address": customers.filter(pl.len().over("street", "city") > 1)["id"],
        "customer uses a device with 4+ customers": uses.filter(pl.col("users") >= 4)["source"].unique(),
    }
    shared = uses.filter(pl.col("users") > 1).join(customers, left_on="source", right_on="id")
    traits["customer shares phone, address and device"] = shared.filter(
        pl.col("source").n_unique().over("target", "phone", "street", "city") > 1
    )["source"].unique()
    for rule, ids in traits.items():
        add(rule, "fraud", len(ids), int(ids.is_in(guilty.implode()).sum()))

    n = min(len(guilty), uses.height)
    add(f"last {n} rows of USES", "fraud", n, int(uses["source"].tail(n).is_in(guilty.implode()).sum()))
    if uses.height:
        # Links written by the same line of code share a date.
        day = uses.group_by("first_seen").len().sort(["len", "first_seen"], descending=True)["first_seen"][0]
        on_day = uses.filter(pl.col("first_seen") == day)["source"]
        add("device link on the busiest date", "fraud", len(on_day), int(on_day.is_in(guilty.implode()).sum()))
    return GiveawayReport(pl.DataFrame(rows))
