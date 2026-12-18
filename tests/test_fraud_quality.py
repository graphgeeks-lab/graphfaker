"""Three changes to what a bank says, each off or on: quiet mules, fraud in counts, fraud over time."""

import json

import numpy as np
import polars as pl
import pytest

from graphfaker.domains import fraud
from graphfaker.domains.fraud.config import LATE_TYPOLOGIES
from graphfaker.domains.fraud.generate import _event_draw
from graphfaker.domains.fraud.hardness import auc
from graphfaker.engine import events
from graphfaker.engine.run import fingerprint

CHANNEL_ENDS = {"PAYS": ["source"], "TRANSFERS": ["source", "target"], "WIRES": ["source"]}


def _counts(run) -> tuple[np.ndarray, np.ndarray]:
    """Transactions per account, and which accounts are fraud."""
    ends = [run.tables.edges[c].select(pl.col(e).alias("a")) for c, es in CHANNEL_ENDS.items() for e in es]
    counts = pl.DataFrame({"a": run.tables.nodes["Account"]["id"]}).join(pl.concat(ends).group_by("a").len(), on="a", how="left").fill_null(0)
    is_fraud = counts["a"].is_in(run.truth["accounts"].filter("is_fraud")["account_id"].implode()).to_numpy()
    return counts["len"].to_numpy().astype(float), is_fraud


def test_a_busy_bank_does_not_make_mules_quiet():
    """A pattern account that is not camouflaged used to lose all its ordinary business. In a bank
    of 100 transactions an account that made it the quietest account there: the count alone scored
    0.69. Its patterns now take the place of only as much business as they add."""
    counts, is_fraud = _counts(fraud.generate(scale=0.005, seed=1, hardness="medium", transactions_per_account=100))
    assert auc(counts, is_fraud) < 0.6


def test_the_settings_change_nothing_when_off():
    plain = fingerprint(fraud.generate(scale=0.003, seed=9))
    assert fingerprint(fraud.generate(scale=0.003, seed=9, count_signal=0.0, drift=0.0)) == plain


def test_count_signal_makes_fraud_busier_with_more_partners():
    quiet, loud = (fraud.generate(scale=0.005, seed=3, count_signal=k) for k in (0.0, 1.0))
    q, fq = _counts(quiet)
    lc, fl = _counts(loud)
    assert np.median(lc[fl]) > 2 * np.median(q[fq])
    assert np.median(lc[~fl]) == pytest.approx(np.median(q[~fq]), rel=0.1)

    def partners(run):
        t = run.tables.edges["TRANSFERS"]
        fraud_ids = run.truth["accounts"].filter("is_fraud")["account_id"].implode()
        return t.filter(pl.col("source").is_in(fraud_ids)).group_by("source").agg(pl.col("target").n_unique())["target"].median()

    assert partners(loud) > 2 * partners(quiet)


def test_with_drift_new_schemes_start_late():
    run = fraud.generate(scale=0.005, seed=2, drift=1.0)
    late = run.truth["patterns"].filter(pl.col("is_fraud") & pl.col("typology").is_in(list(LATE_TYPOLOGIES)))
    assert late.height
    planted = run.truth["transactions"].filter(pl.col("pattern_id").is_in(late["pattern_id"].implode()))
    stamps = pl.concat([run.tables.edges[c].select("tx_id", "timestamp") for c in CHANNEL_ENDS]).join(planted, on="tx_id")["timestamp"]
    period = run.manifest.extra["fraud"]
    start = pl.lit(period["period_start"]).str.to_datetime()
    two_thirds = pl.select(start + pl.duration(days=period["period_days"] * 2 / 3)).item()
    assert stamps.min() >= two_thirds


def test_the_event_draw_is_fixed_by_the_event_and_even():
    block = np.zeros(200_000, dtype=events.EVENT)
    rng = np.random.default_rng(0)
    block["stamp"] = rng.integers(0, 10**15, len(block))
    block["source"], block["target"] = rng.integers(0, 10**6, (2, len(block)))
    block["amount"] = rng.lognormal(4, 1, len(block))
    u = _event_draw(block, 0)
    assert np.array_equal(u, _event_draw(block.copy(), 0))
    assert not np.array_equal(u, _event_draw(block, 1))
    assert (u >= 0).all() and (u < 1).all()
    assert np.histogram(u, 10, (0, 1))[0].min() > 0.095 * len(u)


def test_published_rates_change_nothing_unless_asked():
    assert fingerprint(fraud.generate(scale=0.003, seed=9, rates="assumed")) == fingerprint(fraud.generate(scale=0.003, seed=9))


def test_published_rates_are_what_they_say():
    run = fraud.generate(scale=0.002, seed=4, rates="published")
    edges = run.tables.edges
    counts = {c: edges[c].height for c in CHANNEL_ENDS}
    total = sum(counts.values())
    assert 70 < total / run.tables.nodes["Account"].height < 105
    assert counts["WIRES"] / total < 0.005
    hours = pl.concat([edges[c].select("timestamp") for c in CHANNEL_ENDS])["timestamp"].dt.hour()
    assert ((hours >= 23) | (hours < 6)).mean() < 0.02
    cards = edges["PAYS"].join(run.tables.nodes["Account"].select("id", "account_type"), left_on="source", right_on="id")
    assert 0.30 < (cards["account_type"] == "credit").mean() < 0.55


def test_the_new_options_on_the_command_line(tmp_path):
    from typer.testing import CliRunner

    from graphfaker.cli import app

    out = tmp_path / "bank"
    args = ["fraud", "--scale", "0.0005", "--seed", "2", "--rates", "published", "--count-signal", "0.5", "--drift", "1", "--json", "-q", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    config = json.loads((out / "manifest.json").read_text())["extra"]["fraud"]
    assert (config["rates"], config["count_signal"], config["drift"]) == ("published", 0.5, 1.0)
