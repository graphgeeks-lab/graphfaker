"""The same bank, whichever way it is built.

Large banks are drawn as numbers, filed by day and written out a few days at a time. None of that
may show in the data.
"""

import json

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from graphfaker.cli import app
from graphfaker.domains import fraud
from graphfaker.engine import events

CONFIGS = [
    {"scale": 0.002, "seed": 4},
    {"scale": 0.00001, "seed": 2, "hardness": "low"},
    {"scale": 0.001, "seed": 5, "hardness": "high", "attribute_blend": 0.5, "period_days": 200},
    {"scale": 0.0005, "seed": 6, "transactions_per_account": 60},
]


def _files(root):
    return {str(p.relative_to(root)): pl.read_parquet(p) for p in sorted(root.rglob("*.parquet"))}


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: f"scale={c['scale']}")
def test_writing_straight_to_disk_gives_the_same_files(config, tmp_path):
    run = fraud.generate(**config)
    run.write(tmp_path / "memory")
    manifest = fraud.generate_to(tmp_path / "disk", **config)

    memory, disk = _files(tmp_path / "memory"), _files(tmp_path / "disk")
    assert list(memory) == list(disk)
    for name, frame in memory.items():
        assert frame.schema == disk[name].schema, name
        assert frame.equals(disk[name]), name
    assert manifest.model_dump(exclude={"created_at"}) == run.manifest.model_dump(exclude={"created_at"})
    assert not list((tmp_path / "disk").glob(".events-*")), "the working folder is removed"


def test_threads_do_not_change_the_bank(monkeypatch):
    config = {"scale": 0.02, "seed": 3}  # large enough that searches are split
    many = fraud.generate(**config)
    monkeypatch.setattr(events, "THREADS", 1)
    monkeypatch.setitem(fraud.generate.__globals__, "THREADS", 1)
    one = fraud.generate(**config)
    for name, frame in many.tables.edges.items():
        assert frame.equals(one.tables.edges[name]), name


def test_weighted_positions_are_what_choice_draws():
    weights = np.random.default_rng(0).lognormal(size=5_000)
    p = weights / weights.sum()
    a, b = np.random.default_rng(1), np.random.default_rng(1)
    ours = events.weighted_positions(a, events.cumulative_weights(p), 250_000)
    assert np.array_equal(ours, b.choice(len(p), size=250_000, p=p))
    assert a.random() == b.random()


@pytest.mark.parametrize("size", [1, 3, 40])
def test_weighted_distinct_is_what_choice_draws_without_replacement(size):
    """Sizes up to most of the pool, so that picks repeat and have to be drawn again."""
    weights = np.random.default_rng(0).lognormal(0, 2, size=50)
    weights[7] = 0.0
    p = weights / weights.sum()
    a, b = np.random.default_rng(1), np.random.default_rng(1)
    for _ in range(200):
        ours = events.weighted_distinct(a, events.cumulative_weights(p), weights, size)
        assert np.array_equal(ours, b.choice(50, size=size, replace=False, p=p))
    assert a.random() == b.random()


@pytest.mark.parametrize("on_disk", [False, True])
def test_the_store_keeps_every_event_in_the_order_it_came(on_disk, tmp_path):
    start = np.datetime64("2024-01-01")
    store = events.EventStore(start, 5, tmp_path if on_disk else None)
    rng = np.random.default_rng(2)
    blocks = []
    for k in range(3):
        block = np.zeros(1_000, dtype=events.EVENT)
        block["stamp"] = store.start + rng.integers(0, 5, 1_000) * events.DAY_US  # every time is a tie
        block["source"] = np.arange(1_000) + 1_000 * k
        store.add("PAYS", block)
        blocks.append(block)
    every = np.concatenate(blocks)
    assert store.count("PAYS").sum() == 3_000
    for day in range(5):
        expected = every[store.day_of(every) == day]
        assert np.array_equal(store.day("PAYS", day)["source"], expected["source"])
    assert not len(store.day("WIRES", 0))


def test_a_busier_bank_keeps_its_accounts_and_patterns():
    quiet, busy = (fraud.generate(scale=0.002, seed=8, transactions_per_account=n) for n in (9, 45))
    size = [sum(run.tables.edges[c].height for c in ("PAYS", "TRANSFERS", "WIRES")) for run in (quiet, busy)]
    assert 4.5 < size[1] / size[0] < 5.5
    assert quiet.tables.nodes["Account"].height == busy.tables.nodes["Account"].height
    columns = ["typology", "n_accounts", "is_fraud"]
    assert quiet.truth["patterns"].select(columns).equals(busy.truth["patterns"].select(columns))


def test_low_memory_on_the_command_line(tmp_path):
    out = tmp_path / "bank"
    args = ["fraud", "--scale", "0.0005", "--seed", "1", "--low-memory", "-q", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads((out / "manifest.json").read_text())["node_counts"]["Account"] == 5_000
    refused = CliRunner().invoke(app, [*args, "--sink", "duckdb"])
    assert refused.exit_code != 0
