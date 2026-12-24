"""Collusion rings: an opt-in pattern of quiet accounts trading among themselves, with honest twins."""

import logging

import numpy as np
import polars as pl
import pytest

from graphfaker.domains import fraud

logging.disable(logging.CRITICAL)


def _bank(**kw):
    return fraud.generate(scale=0.002, seed=3, hardness=kw.pop("hardness", "medium"), **kw)


def test_no_rings_leaves_the_bank_exactly_as_it_was():
    plain, zero = _bank(), _bank(collusion_rings=0.0)
    for name in ("PAYS", "TRANSFERS", "WIRES"):
        assert plain.tables.edges[name].equals(zero.tables.edges[name])
    assert plain.truth["accounts"].equals(zero.truth["accounts"])


def test_rings_are_counted_per_ten_thousand_accounts_and_twinned_by_decoy_ratio():
    for hardness, circles in (("low", 0), ("medium", 5), ("high", 10)):
        patterns = _bank(collusion_rings=5.0, hardness=hardness).truth["patterns"].filter(
            pl.col("typology") == "collusion_ring")
        assert patterns.filter(pl.col("is_fraud")).height == 10  # 5 per 10,000 of 20,000 accounts
        assert patterns.filter(~pl.col("is_fraud")).height == circles


def test_rings_are_dense_and_made_of_quiet_accounts():
    run = _bank(collusion_rings=5.0)
    accounts = run.truth["accounts"]
    ring = accounts.filter((pl.col("typology") == "collusion_ring") & pl.col("is_fraud"))
    transfers = run.tables.edges["TRANSFERS"]
    for pid in ring["pattern_id"].unique().to_list():
        members = set(ring.filter(pl.col("pattern_id") == pid)["account_id"].to_list())
        inside = transfers.filter(pl.col("source").is_in(members) & pl.col("target").is_in(members))
        pairs = {frozenset(p) for p in zip(inside["source"].to_list(), inside["target"].to_list())}
        possible = len(members) * (len(members) - 1) / 2
        assert len(pairs) / possible > 0.4, "a ring is a dense group, not a chain"


def test_rings_leave_no_giveaway():
    from graphfaker.domains.fraud.giveaways import giveaway_report

    report = giveaway_report(_bank(collusion_rings=5.0, hardness="high"))
    assert report.giveaways.height == 0


@pytest.mark.parametrize("value", [-1.0])
def test_negative_ring_rate_is_refused(value):
    with pytest.raises(ValueError):
        fraud.FraudConfig(scale=0.002, collusion_rings=value)


def test_ring_members_and_friends_have_their_roles():
    run = _bank(collusion_rings=5.0)
    ring = run.truth["accounts"].filter(pl.col("typology") == "collusion_ring")
    assert ring.height > 0
    assert np.all(ring["role"].is_in(["member", "friend"]).to_numpy())
