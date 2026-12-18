"""What only planted events had, and histories that could not have happened.

Found by looking at every row of larger networks. Most are too rare to see at the sizes the other
tests use, so these plant many patterns in a small one.
"""

import datetime as dt

import polars as pl
import pytest

from graphfaker.domains import supply_chain
from graphfaker.domains.supply_chain import process
from graphfaker.domains.supply_chain.config import PLAYS

CHANNELS = (process.ORDERS, process.SHIPS, process.INVOICES, process.INTERCOMPANY)


@pytest.fixture(scope="module", params=["low", "medium", "high"])
def run(request):
    with pytest.MonkeyPatch.context() as patch:  # several blocks of orders, as in a large network
        patch.setattr(process, "PROCESS", process.PROCESS.model_copy(update={"block_events": 30_000}))
        return supply_chain.generate(scale=0.01, seed=3, hardness=request.param, patterns=dict.fromkeys(PLAYS, 60))


def _events(run, channel):
    labels = run.truth["events"].select("event_id", pl.lit(True).alias("planted"))
    return run.tables.edges[channel].join(labels, on="event_id", how="left").with_columns(pl.col("planted").fill_null(False))


def test_a_reference_is_the_event_it_follows(run):
    """References kept the number an event was drawn with, so they pointed at unrelated events,
    and a planted one read ``evt_p12``."""
    orders, ships, invoices = (_events(run, c) for c in (process.ORDERS, process.SHIPS, process.INVOICES))
    placed = orders.select(
        pl.col("event_id").alias("reference"), pl.col("target").alias("supplier"), pl.col("source").alias("plant"),
        pl.col("timestamp").alias("before"), pl.col("planted").alias("followed_planted"),
    )  # fmt: skip
    sent = ships.select(
        pl.col("event_id").alias("reference"), pl.col("source").alias("supplier"), pl.col("target").alias("plant"),
        pl.col("timestamp").alias("before"), pl.col("planted").alias("followed_planted"),
    )  # fmt: skip
    for frame, earlier in ((ships, placed), (invoices, pl.concat([placed, sent]))):
        quoted = frame.filter(pl.col("reference").str.starts_with("evt_"))
        found = quoted.join(earlier, on="reference")
        assert found.height == quoted.height, "a reference to nothing"
        assert (found["source"] == found["supplier"]).all() and (found["target"] == found["plant"]).all()
        assert (found["before"] < found["timestamp"]).all()
        assert (found["planted"] == found["followed_planted"]).all()
    ordinary = ~pl.col("planted")
    assert ships.filter(ordinary)["reference"].str.starts_with("evt_").all()
    assert invoices.filter(ordinary & (pl.col("reference") == "")).height > 0, "or an empty one is a planted one"


def test_planted_events_keep_office_hours_and_stay_off_the_edges(run):
    start = dt.datetime(2026, 1, 1)
    end = start + dt.timedelta(days=180)
    for channel in CHANNELS:
        planted = _events(run, channel).filter("planted")["timestamp"]
        assert len(planted), channel
        assert not planted.is_in([start, end]).any(), channel
        if channel in (process.ORDERS, process.INTERCOMPANY):
            assert planted.dt.hour().is_between(8, 17).all(), channel


def test_planted_trade_has_a_contract_and_a_part_the_plant_uses(run):
    edges = run.tables.edges
    contracts = edges["SUPPLIES"].select("source", "target")
    for channel, on in {process.ORDERS: ["target", "source"], process.SHIPS: ["source", "target"], process.INVOICES: ["source", "target"]}.items():
        assert edges[channel].join(contracts, left_on=on, right_on=["source", "target"], how="anti").height == 0, channel
    uses = edges["PRODUCES"].select("source", pl.col("target").alias("reference"))
    assert edges[process.ORDERS].join(uses, on=["source", "reference"], how="anti").height == 0


def test_nobody_trades_before_being_on_the_books(run):
    opened = run.tables.nodes["Supplier"].select("id", "onboarded_at")
    for channel, ends in process.ENDS.items():
        for end in (end for end, label in zip(("source", "target"), ends) if label == "Supplier"):
            frame = run.tables.edges[channel].join(opened, left_on=end, right_on="id")
            assert frame.filter(pl.col("timestamp").dt.date() < pl.col("onboarded_at")).height == 0, (channel, end)


def test_the_data_does_not_depend_on_what_else_is_in_memory():
    """Identifiers were given out by the codes of a Categorical, which the whole process shares."""
    alone = supply_chain.generate(scale=0.001, seed=1)
    kept = pl.Series([f"text {i}" for i in range(1_000)]).cast(pl.Categorical)
    crowded = supply_chain.generate(scale=0.001, seed=1)
    assert len(kept) and alone.tables.nodes["Supplier"].equals(crowded.tables.nodes["Supplier"])
