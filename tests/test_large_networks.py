"""The same supply chain, whichever way it is built.

Large networks are drawn as numbers, filed by day and written out a few days at a time. None of
that may show in the data. That the numbers are the ones older versions drew is held by the
digest in ``test_process.py``.
"""

import json

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from graphfaker.cli import app
from graphfaker.domains import supply_chain
from graphfaker.domains.supply_chain import process
from graphfaker.engine.people import attach
from graphfaker.engine.seeding import Streams

CONFIGS = [
    {"scale": 0.01, "seed": 4},
    {"scale": 0.0001, "seed": 2, "hardness": "low"},
    {"scale": 0.004, "seed": 5, "hardness": "high", "period_days": 365},
    {"scale": 0.002, "seed": 6, "patterns": {}},
]


def _files(root):
    return {str(p.relative_to(root)): pl.read_parquet(p) for p in sorted(root.rglob("*.parquet"))}


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: f"scale={c['scale']}")
def test_writing_straight_to_disk_gives_the_same_files(config, tmp_path):
    run = supply_chain.generate(**config)
    run.write(tmp_path / "memory")
    manifest = supply_chain.generate_to(tmp_path / "disk", **config)

    memory, disk = _files(tmp_path / "memory"), _files(tmp_path / "disk")
    assert list(memory) == list(disk)
    for name, frame in memory.items():
        assert frame.schema == disk[name].schema, name
        assert frame.equals(disk[name]), name
    assert manifest.model_dump(exclude={"created_at"}) == run.manifest.model_dump(exclude={"created_at"})
    assert not list((tmp_path / "disk").glob(".events-*")), "the working folder is removed"


def test_threads_do_not_change_the_network(monkeypatch):
    config = {"scale": 0.02, "seed": 3}
    many = supply_chain.generate(**config)
    monkeypatch.setitem(supply_chain.generate.__globals__, "THREADS", 1)
    one = supply_chain.generate(**config)
    for name, frame in many.tables.edges.items():
        assert frame.equals(one.tables.edges[name]), name


def test_a_column_drawn_in_blocks_is_the_column_drawn_at_once(monkeypatch):
    monkeypatch.setattr(process, "PROCESS", process.PROCESS.model_copy(update={"block_events": 1_001}))
    draws = {
        "weights": lambda rng, n: rng.random(n),
        "positions": lambda rng, n: rng.integers(0, 12_345, size=n),
        "amounts": lambda rng, n: rng.lognormal(3.0, 0.6, size=n),
    }
    for name, draw in draws.items():
        a, b = np.random.default_rng(1), np.random.default_rng(1)
        assert np.array_equal(process._column(lambda n, a=a, draw=draw: draw(a, n), 5_003, "f8"), draw(b, 5_003)), name
        assert a.random() == b.random(), name


def test_people_fill_every_seat_and_nobody_is_left_out():
    companies = pl.Series([f"co_{i}" for i in range(4_000)])
    people, links = attach(Streams.root(5), companies)
    assert set(links["person"]) == set(people["id"])
    assert links["company"].is_in(companies.implode()).all()
    assert set(links["role"]) == {"Executive", "Contact"}
    assert people["name"].null_count() == 0 and people["last"].null_count() > 0
    assert attach(Streams.root(5), companies.head(3))[0].height == 0


def test_low_memory_on_the_command_line(tmp_path):
    out = tmp_path / "chain"
    args = ["generate", "supply_chain", "--scale", "0.002", "--seed", "1", "--low-memory", "-q", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    counts = json.loads((out / "manifest.json").read_text())["edge_counts"]
    assert counts["ORDERS"] == pl.read_parquet(out / "edges" / "ORDERS.parquet").height
    assert CliRunner().invoke(app, [*args, "--sink", "duckdb"]).exit_code != 0
    assert CliRunner().invoke(app, ["generate", "social", "--low-memory", "--out", str(tmp_path / "no")]).exit_code != 0
