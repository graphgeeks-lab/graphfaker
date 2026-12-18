"""The same bank, whichever way it is built.

Large banks are drawn as numbers, filed by day and written out a few days at a time. None of that
may show in the data.
"""

import importlib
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


def test_cutting_days_finer_does_not_change_the_bank(monkeypatch, tmp_path):
    """Busy banks sort a day in slices. Here a small one is cut as finely as it goes, both ways."""
    config = {"scale": 0.002, "seed": 4, "transactions_per_account": 30}
    whole = fraud.generate(**config)
    monkeypatch.setitem(fraud.generate.__globals__, "ROWS_PER_SLICE", 1)
    cut = fraud.generate(**config)
    for kind in ("nodes", "edges"):
        for name, frame in getattr(whole.tables, kind).items():
            assert frame.equals(getattr(cut.tables, kind)[name]), name
    for name, frame in whole.truth.items():
        assert frame.equals(cut.truth[name]), name
    whole.write(tmp_path / "whole")
    fraud.generate_to(tmp_path / "cut", **config)
    assert _files(tmp_path / "whole").keys() == _files(tmp_path / "cut").keys()
    for name, frame in _files(tmp_path / "whole").items():
        assert frame.equals(_files(tmp_path / "cut")[name]), name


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


@pytest.mark.parametrize("slices", [1, 24])
@pytest.mark.parametrize("on_disk", [False, True])
def test_the_store_keeps_every_event_in_the_order_it_came(on_disk, slices, tmp_path):
    start = np.datetime64("2024-01-01")
    store = events.EventStore(start, 5, tmp_path if on_disk else None, slices=slices)
    rng = np.random.default_rng(2)
    blocks = []
    for k in range(3):
        block = np.zeros(1_000, dtype=events.EVENT)
        block["stamp"] = store.start + rng.integers(0, 5 * 24, 1_000) * (events.DAY_US // 24)  # plenty of ties
        block["source"] = np.arange(1_000) + 1_000 * k
        store.add("PAYS", block)
        blocks.append(block)
    every = np.concatenate(blocks)
    assert store.count("PAYS").sum() == 3_000
    for part in range(store.size):
        expected = every[store.slice_of(every) == part]
        assert np.array_equal(store.day("PAYS", part)["source"], expected["source"])
    whole_days = [piece for day in range(5) for piece in store.slices_of_day("PAYS", day)]
    assert [len(p) for p in whole_days] == [len(store.day("PAYS", part)) for part in range(store.size)]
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


def test_a_big_bank_writes_each_channel_as_parts_in_time_order(monkeypatch, tmp_path):
    """Above ``SPLIT_ABOVE`` each channel is a folder of parts, a run of days each, written at once.
    Read in name order they are the single file, row for row."""
    module = importlib.import_module("graphfaker.domains.fraud.generate")

    config = {"scale": 0.002, "seed": 5, "transactions_per_account": 30}
    whole = fraud.generate(**config)
    monkeypatch.setattr(module, "SPLIT_ABOVE", 1)
    monkeypatch.setattr(module, "PART_ROWS", 40_000)
    manifest = fraud.generate_to(tmp_path / "parts", **config)
    for channel in ("PAYS", "TRANSFERS", "WIRES"):
        folder = tmp_path / "parts" / "edges" / f"{channel}.parquet"
        assert folder.is_dir() and len(list(folder.glob("part-*.parquet"))) > 3
        assert pl.read_parquet(folder).equals(whole.tables.edges[channel]), channel
        assert manifest.edge_counts[channel] == whole.tables.edges[channel].height
    for name, frame in whole.truth.items():
        assert pl.read_parquet(tmp_path / "parts" / "truth" / f"{name}.parquet").equals(frame), name
    # A database loader points at the parts, and a smaller bank written over it replaces the folder.
    from graphfaker.sinks.duckdb import _Source

    sql, _ = _Source(tmp_path / "parts")(whole.tables.edges["PAYS"], "edges", "PAYS.parquet")
    assert sql.endswith("/*.parquet')")
    monkeypatch.setattr(module, "SPLIT_ABOVE", 10**12)
    fraud.generate_to(tmp_path / "parts", force=True, **config)
    assert (tmp_path / "parts" / "edges" / "PAYS.parquet").is_file()
