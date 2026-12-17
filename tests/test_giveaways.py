"""The fraud must be found in the fraud, not in how the bank was built.

A blind test run on 1.7.0 banks found rows and traits that only planted data had: the last rows
of every file, every account opened during the period, every shared phone or address, every
device with four or more customers, and the memo "order".
"""

import datetime as dt

import polars as pl
import pytest

from graphfaker.domains import coordination, fraud, supply_chain
from graphfaker.domains.fraud.config import FraudConfig
from graphfaker.domains.fraud.giveaways import giveaway_report

SCALE = 0.002


@pytest.fixture(scope="module", params=["low", "medium", "high"])
def bank(request):
    return fraud.generate(scale=SCALE, seed=11, hardness=request.param)


def test_no_rule_about_how_the_bank_was_built_finds_the_fraud(bank):
    report = giveaway_report(bank)
    assert report.giveaways.height == 0, report.summary()


def test_the_report_catches_a_planted_giveaway(bank):
    """Put the opening-date leak back and the report must see it."""
    start = FraudConfig().period_start
    guilty = bank.truth["accounts"].filter(pl.col("is_fraud"))["account_id"].unique()
    accounts = bank.tables.nodes["Account"]
    opened = pl.when(pl.col("id").is_in(guilty.implode())).then(pl.lit(start)).otherwise(
        pl.lit(start - dt.timedelta(days=100)))  # fmt: skip
    nodes = {**bank.tables.nodes, "Account": accounts.with_columns(opened.alias("opened_at"))}
    leaky = type(bank)(schema=bank.schema, tables=type(bank.tables)(nodes=nodes, edges=bank.tables.edges),
                       manifest=bank.manifest, truth=bank.truth)  # fmt: skip
    assert "account opened during the period" in giveaway_report(leaky).giveaways["rule"].to_list()


def test_honest_customers_open_accounts_and_share_things(bank):
    rules = {r["rule"]: r for r in giveaway_report(bank).rules.iter_rows(named=True)}
    for rule in ("account opened during the period", "customer shares a phone", "customer shares an address",
                 "customer uses a device with 4+ customers", "customer shares phone, address and device"):
        row = rules[rule]
        assert row["flagged"] - row["planted"] >= 10, row


@pytest.mark.parametrize("pack, key", [(fraud, "tx_id"), (coordination, "event_id"), (supply_chain, "event_id")])
def test_event_files_are_in_time_order(pack, key):
    run = pack.generate(scale=SCALE, seed=3)
    for name, frame in run.tables.edges.items():
        if key in frame.columns:
            rank = frame[key].str.split("_").list.last().cast(pl.Int64)
            assert rank.is_sorted(), name
            assert frame["timestamp"].is_sorted(), name


def test_a_device_is_first_seen_no_later_than_its_first_user(bank):
    uses = bank.tables.edges["USES"].group_by("target").agg(pl.col("first_seen").min().alias("first_use"))
    devices = bank.tables.nodes["Device"].join(uses, left_on="id", right_on="target")
    assert (devices["first_seen"] <= devices["first_use"]).all()


def test_no_account_transacts_before_it_opens():
    """A mule that was already in another pattern used to get an opening date after that one's
    transactions. Rare, so many mules share a small bank here."""
    run = fraud.generate(scale=0.002, seed=1, patterns={"mule_network": 60, "structuring": 60, "fan_in": 60})
    opened = run.tables.nodes["Account"].select("id", "opened_at")
    for channel, ends in {"PAYS": ["source"], "TRANSFERS": ["source", "target"], "WIRES": ["source"]}.items():
        for end in ends:
            frame = run.tables.edges[channel].join(opened, left_on=end, right_on="id")
            early = frame.filter(pl.col("timestamp").dt.date() < pl.col("opened_at"))
            assert early.height == 0, (channel, end)
