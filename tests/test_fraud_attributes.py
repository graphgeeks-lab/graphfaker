"""``attribute_blend``: how much fraud accounts' own attributes give them away."""

import numpy as np
import polars as pl
import pytest

from graphfaker.domains import fraud
from graphfaker.domains.fraud.config import HARDNESS_PROFILES, FraudConfig
from graphfaker.domains.fraud.entities import RISK_PROFILE
from graphfaker.domains.fraud.hardness import auc

SCALE = 0.002
SEED = 7


def _bank(blend: float | None):
    kwargs = {} if blend is None else {"attribute_blend": blend}
    return fraud.generate(scale=SCALE, seed=SEED, hardness="medium", **kwargs)


@pytest.fixture(scope="module")
def banks():
    return {b: _bank(b) for b in (None, 1.0, 0.5, 0.0)}


def _fraud_accounts(run) -> set[str]:
    acc = run.truth["accounts"]
    return set(acc.filter(pl.col("is_fraud"))["account_id"].to_list())


def _age_days(run) -> np.ndarray:
    start = FraudConfig().period_start
    opened = run.tables.nodes["Account"]["opened_at"].to_list()
    return np.array([(start - d).days for d in opened], dtype=float)


def test_every_level_leaves_attributes_alone():
    assert all(p.attribute_blend == 1.0 for p in HARDNESS_PROFILES.values())


def test_blend_one_is_the_default_bank(banks):
    default, one = banks[None], banks[1.0]
    for name in default.tables.nodes:
        assert default.tables.nodes[name].equals(one.tables.nodes[name]), name
    for name in default.tables.edges:
        assert default.tables.edges[name].equals(one.tables.edges[name]), name


def test_the_graph_does_not_move(banks):
    """Only attributes change: the transactions, the other node tables and the truth are the same."""
    base = banks[1.0]
    for blend in (0.5, 0.0):
        run = banks[blend]
        for name in base.tables.edges:
            # OWNS carries the opening date as ``since``; its pairs do not move.
            columns = ["source", "target"] if name == "OWNS" else base.tables.edges[name].columns
            assert run.tables.edges[name].select(columns).equals(base.tables.edges[name].select(columns)), (blend, name)
        for name in base.tables.nodes:
            if name != "Account":
                assert run.tables.nodes[name].equals(base.tables.nodes[name]), (blend, name)
        assert run.truth["accounts"].equals(base.truth["accounts"])


def test_only_fraud_accounts_change(banks):
    base, zero = banks[1.0], banks[0.0]
    changed = base.tables.nodes["Account"].join(
        zero.tables.nodes["Account"], on="id", suffix="_z"
    ).filter(
        (pl.col("account_type") != pl.col("account_type_z"))
        | (pl.col("status") != pl.col("status_z"))
        | (pl.col("balance") != pl.col("balance_z"))
        | (pl.col("opened_at") != pl.col("opened_at_z"))
    )["id"].to_list()
    assert changed
    assert set(changed) <= _fraud_accounts(base)


def test_profiled_accounts_still_open_before_the_period(banks):
    """The risk profile opens accounts recently, never inside the period, so no
    transaction predates its account."""
    run = banks[0.0]
    accounts = run.tables.nodes["Account"].select("id", "opened_at")
    for rel in ("PAYS", "TRANSFERS", "WIRES"):
        for end in ("source", "target"):
            joined = run.tables.edges[rel].join(accounts, left_on=end, right_on="id")
            assert (joined["timestamp"].dt.date() >= joined["opened_at"]).all(), (rel, end)


def test_age_carries_more_signal_as_the_blend_falls(banks):
    scores = []
    for blend in (1.0, 0.5, 0.0):
        run = banks[blend]
        ids = run.tables.nodes["Account"]["id"].to_list()
        fraud_ids = _fraud_accounts(run)
        y = np.array([i in fraud_ids for i in ids], dtype=int)
        scores.append(auc(_age_days(run), y))
    assert scores[0] < scores[1] < scores[2]
    assert scores[2] > 0.9


def test_profile_values_are_the_declared_ones(banks):
    run = banks[0.0]
    fraud_ids = _fraud_accounts(run)
    acc = run.tables.nodes["Account"].filter(pl.col("id").is_in(list(fraud_ids)))
    assert set(acc["account_type"].unique().to_list()) <= set(RISK_PROFILE["account_type"])
    assert set(acc["status"].unique().to_list()) <= set(RISK_PROFILE["status"])


def test_out_of_range_blend_is_refused():
    with pytest.raises(ValueError):
        FraudConfig(attribute_blend=1.5)


def test_the_manifest_records_it(banks):
    assert banks[0.5].manifest.extra["fraud"]["attribute_blend"] == 0.5
