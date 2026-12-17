"""Assembly: run the steps in order and return a :class:`GraphRun`.

The order matters and is part of what a seed reproduces. Entities, then the
network, then the patterns (so they can recruit before the ordinary traffic
exists), then the legitimate events filtered by what the patterns did, then
one pass over the days that numbers every event in time order and writes it
out, and the truth.
"""

from __future__ import annotations

import datetime as dt
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import polars as pl

from graphfaker import __version__
from graphfaker.backends.tables import ID, SOURCE, GraphTables, ParquetAppender, write_parquet
from graphfaker.domains.supply_chain import entities, patterns, process
from graphfaker.domains.supply_chain.config import SupplyChainConfig
from graphfaker.engine.events import DAY_US, ROWS_IN_FLIGHT, THREADS, EventStore, in_order, joined
from graphfaker.engine.run import DEFAULT_SHARD_SIZE, GraphRun, Manifest, clear_stale_tables
from graphfaker.engine.seeding import Streams
from graphfaker.logger import logger

#: Events to hold back from the legitimate budget for each pattern, so that
#: a run lands near the budget rather than over it.
EVENTS_PER_PATTERN = 24

#: Camouflage, in this pack, is displacement. A supplier is a company with a
#: business, so hiding a scheme does not mean doing nothing else: it means
#: doing the scheme *instead of* part of the ordinary work, so that the
#: total stays where it was. At ``low`` the pattern's events are added on
#: top and the supplier is a volume outlier; at ``high`` an equivalent share
#: of its ordinary traffic goes away while the pattern runs and the total
#: says nothing.
#:
#: This replaced stripping the member's activity outright, which was
#: borrowed from the fraud pack and is wrong here. A mule account that only
#: ever forwards money is a real thing; a supplier that stops trading
#: entirely is not hiding, it is just a different kind of odd, and it made
#: ``low`` hardness *harder* than ``high`` for the structural plays.
MAX_DISPLACEMENT = 0.9


#: The tables a run can have, in the order it lists them.
NODES = ("Supplier", "Plant", "Warehouse", "Customer", "Product", "Carrier", "Person")
RELATIONSHIPS = ("SUPPLIES", "SUBCONTRACTS", "PRODUCES", "STOCKS", "SERVES", "HAULS", "CONTACT_AT", "EXECUTIVE_AT")
CHANNELS = (process.ORDERS, process.SHIPS, process.INVOICES, process.INTERCOMPANY, process.DELIVERS)
#: What building a network reads of the node tables once they are finished. Of the rest, the id.
READ_COLUMNS = {
    "Plant": [ID, "capacity_units"],
    "Warehouse": [ID, "capacity_pallets", entities.REGION],
    "Customer": [ID, "annual_spend", entities.REGION],
    "Product": [ID, "unit_cost"],
    "Carrier": [ID, "mode"],
}
TRUTH = ("patterns", "suppliers", "events", "region", "category")


def generate(
    config: SupplyChainConfig | None = None,
    *,
    seed: int | None = None,
    shard_size: int = DEFAULT_SHARD_SIZE,
    workers: int = 1,
    **overrides,
) -> GraphRun:
    """A supply chain network with labelled procurement patterns in it."""
    config = SupplyChainConfig(**{**(config.model_dump() if config else {}), **overrides})
    network = _Network(config, seed, shard_size, workers)
    nodes, edges = network.entities()
    network.events(None)
    parts: dict[str, list[pl.DataFrame]] = {channel: [] for channel in CHANNELS}
    for day in network.days():
        for channel, frame in day.items():
            parts[channel].append(frame)
    del network.store  # the same events as numbers
    edges |= {channel: joined(frames) for channel, frames in parts.items() if frames}
    manifest = network.manifest({k: f.height for k, f in nodes.items()}, {k: f.height for k, f in edges.items()})
    return GraphRun(
        schema=network.schema,
        tables=GraphTables(nodes=nodes, edges=edges),
        manifest=manifest,
        truth=network.truth(),
    )


def generate_to(
    directory: str | Path,
    config: SupplyChainConfig | None = None,
    *,
    seed: int | None = None,
    shard_size: int = DEFAULT_SHARD_SIZE,
    workers: int = 1,
    force: bool = False,
    **overrides,
) -> Manifest:
    """Generate the network straight to ``directory``, for one that does not fit in memory.

    The data is what ``generate(...).write(directory)`` gives for the same arguments. The events
    wait on disk as numbers, 37 bytes each, in a folder inside ``directory`` that is removed at
    the end, and are written out a few days at a time.
    """
    config = SupplyChainConfig(**{**(config.model_dump() if config else {}), **overrides})
    network = _Network(config, seed, shard_size, workers)
    root = Path(directory)
    clear_stale_tables(root, {"nodes": set(NODES), "edges": {*RELATIONSHIPS, *CHANNELS}, "truth": set(TRUTH)}, force=force)
    for folder in ("nodes", "edges", "truth"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    needed = config.event_budget * process.EVENT.itemsize
    if shutil.disk_usage(root).free < needed:
        raise OSError(f"{root} needs at least {needed / 1e9:.0f} GB free to hold the events while they are sorted")

    def finished(name: str, table: pl.DataFrame) -> pl.DataFrame:
        write_parquet(table, root / "nodes" / f"{name}.parquet")
        return table.select(READ_COLUMNS.get(name, [ID]))

    nodes, edges = network.entities(finished)
    counts = {kind: {k: f.height for k, f in tables.items()} for kind, tables in (("nodes", nodes), ("edges", edges))}
    for name, frame in edges.items():
        write_parquet(frame, root / "edges" / f"{name}.parquet")
    del nodes, edges
    with tempfile.TemporaryDirectory(dir=root, prefix=".events-") as waiting:
        network.events(Path(waiting))
        with ParquetAppender(root / "edges", CHANNELS) as files:
            for day in network.days():
                files.write(day)
    counts["edges"] |= {channel: rows for channel, rows in files.rows.items() if rows}
    for name, frame in network.truth().items():
        write_parquet(frame, root / "truth" / f"{name}.parquet")
    # A small network may have no people, or no events in a channel: what an earlier run left
    # there is not part of this one.
    clear_stale_tables(root, {"nodes": set(counts["nodes"]), "edges": set(counts["edges"])}, force=True)
    network.schema.to_yaml(root / "schema.yaml")
    manifest = network.manifest(counts["nodes"], counts["edges"])
    manifest.write(root / "manifest.json")
    return manifest


class _Network:
    """One run, in the order its random streams are drawn: entities, then events, then days.

    Where the result goes is the caller's business, which is what lets :func:`generate` and
    :func:`generate_to` give the same network.
    """

    def __init__(self, config: SupplyChainConfig, seed: int | None, shard_size: int, workers: int):
        self.config, self.seed, self.shard_size, self.workers = config, seed, shard_size, workers
        self.schema = entities.schema(config)
        # Eight children, with addresses, names, people and identifier coverage
        # last: a stream of their own means adding them left every other draw in
        # the run where it was. Children are taken in order, so asking for one
        # more does not move the earlier ones.
        (
            self.node_streams,
            self.structure_streams,
            self.pattern_streams,
            self.event_streams,
            self.address_streams,
            self.name_streams,
            self.people_streams,
            self.coverage_streams,
        ) = Streams.root(seed).spawn(8)

    def entities(
        self, finished: Callable[[str, pl.DataFrame], pl.DataFrame] = lambda name, table: table
    ) -> tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame]]:
        """The node tables and the relationships between them, with the patterns already drawn.

        ``finished`` is given each node table once nothing more will change in it, and returns
        what is to be kept of it, which is at least :data:`READ_COLUMNS`.
        """
        config = self.config
        # 1. Entities.
        tables, self.latent = entities.build_nodes(config, self.node_streams, self.shard_size, self.workers)
        rng = self.structure_streams.rng
        tables = entities.add_addresses(tables, self.address_streams)
        tables = entities.add_names(tables, self.name_streams)
        tables = entities.add_identifiers(tables, self.coverage_streams)
        for name in tables:
            if name != "Supplier":  # the patterns may move a supplier's onboarding date
                tables[name] = finished(name, tables[name])
        tables, person_edges = entities.add_people(tables, self.people_streams)
        people = tables["Person"].height if "Person" in tables else 0
        if people:
            tables["Person"] = finished("Person", tables["Person"])
        tables["Supplier"] = entities.add_onboarding_dates(tables["Supplier"], config, rng)
        logger.info(
            "supply_chain: %d suppliers, %d plants, %d warehouses, %d customers, %d people",
            tables["Supplier"].height,
            tables["Plant"].height,
            tables["Warehouse"].height,
            tables["Customer"].height,
            people,
        )

        # 2. The network: contracts, tiers, lanes.
        self.structure = entities.structural_edges(config, tables, rng)
        pop = self.pop = process.Population(tables, config)
        self.contracts = process.Contracts(pop, self.structure["SUPPLIES"], self.structure["PRODUCES"], rng)

        # 3. Patterns first, so they recruit from the whole supplier base rather
        #    than from whoever happens to be busy.
        networked, neighbours = _group_structure(pop, self.structure.get("SUBCONTRACTS"))
        injection = self.injection = patterns.inject(
            self.pattern_streams.rng, pop, self.contracts, config, networked, neighbours
        )
        logger.info(
            "supply_chain: %d patterns (%d fraudulent, %d legitimate), %d events",
            len(injection.patterns),
            sum(p.is_fraud for p in injection.patterns),
            sum(not p.is_fraud for p in injection.patterns),
            sum(f.height for f in injection.events.values()),
        )

        # 4. What the patterns did to the entities themselves.
        self.onboarded = _onboarding(pop, injection)
        tables["Supplier"] = finished("Supplier", _apply_fresh_suppliers(tables["Supplier"], pop, self.onboarded))
        edges = {**self.structure, **person_edges}
        return tables, {name: edges[name] for name in RELATIONSHIPS if name in edges}

    def events(self, directory: Path | None) -> None:
        """Draw every event and file it by day, in memory or in ``directory``."""
        config, pop, injection = self.config, self.pop, self.injection
        store = self.store = EventStore(pop.period_start, pop.period_days, directory, process.EVENT)

        # 5. The ordinary traffic, a block at a time, filtered as it is produced.
        # Only a shell opened to order has no ordinary business; everyone else
        # keeps theirs and has it displaced instead.
        stripped = np.zeros(pop.n_suppliers, dtype=bool)
        stripped[[i for i in injection.stripped_suppliers if i in injection.fresh_suppliers]] = True
        starts, ends = _pattern_windows(injection, pop.n_suppliers)
        # Nor does a new supplier trade before it is on the books.
        opened = np.full(pop.n_suppliers, np.iinfo(np.int64).min)
        for index, day in self.onboarded.items():
            opened[index] = day.astype("datetime64[us]").astype(np.int64)
        reserve = len(injection.patterns) * EVENTS_PER_PATTERN
        budget = max(1_000, config.event_budget - reserve)
        ordinary = process.expected_events(pop, self.contracts, self.structure, budget)
        in_window = ordinary * np.clip((ends.astype(float) - starts) / (pop.period_days * DAY_US), 0, 1)
        displacement = np.minimum(
            MAX_DISPLACEMENT,
            config.profile.activity_camouflage * _planted_on(pop, injection) / np.maximum(in_window, 1),
        )
        rng = self.event_streams.rng

        def emit(channel: str, events: np.ndarray) -> None:
            """What a pattern's members were not doing while they ran it.

            A shell supplier opened to receive invoices has no ordinary
            business at all. Everyone else keeps theirs, less a share while the
            pattern runs: at ``low`` nothing is displaced and a member is a
            volume outlier, at ``high`` as much goes as the pattern adds and the
            total says nothing. An order goes with its shipment and its invoice.
            """
            suppliers = [end for end, label in zip(("source", "target"), process.ENDS[channel]) if label == "Supplier"]
            if stripped.any():
                events = events[~np.any([stripped[events[end]] for end in suppliers], axis=0)] if suppliers else events
            if injection.patterns and len(events):
                # Drawn for every channel, used for two: the draws come out of the same stream as
                # the traffic, so leaving some out would change all that follows.
                draws, stamps = rng.random(len(events)), events["stamp"]
                if channel in (process.ORDERS, process.INTERCOMPANY):
                    keep = np.ones(len(events), dtype=bool)
                    for end in suppliers:
                        who = events[end]
                        keep &= (draws >= displacement[who]) | (stamps < starts[who]) | (stamps > ends[who])
                    events = events[keep]
            for end in suppliers:
                events = events[events["stamp"] >= opened[events[end]]]
            # Goods and a bill for an order that was never placed would give a new supplier away.
            if channel == process.ORDERS:
                placed[events["made"]] = True
            elif channel in (process.SHIPS, process.INVOICES):
                events = events[placed[events["made"]]]
            store.add(channel, events)

        placed = np.zeros(process.event_counts(budget)[process.ORDERS], dtype=bool)
        process.legitimate_events(rng, pop, self.contracts, self.structure, budget, emit)
        logger.info("supply_chain: %d legitimate events", sum(int(store.count(channel).sum()) for channel in CHANNELS))
        del self.contracts, self.structure

        # 6. The planted events, the last ones in, numbered as they were drawn.
        planted = sum(frame.height for frame in injection.events.values())
        self.planted_references = pl.repeat("", planted, dtype=pl.String, eager=True)
        self.planted: dict[str, np.ndarray] = {}
        for channel in CHANNELS:
            frame = injection.events.get(channel)
            if frame is None:
                continue
            drawn = frame["event_id"].str.strip_prefix(patterns.PLANTED_ID).cast(pl.Int64).to_numpy()
            self.planted[channel] = drawn
            self.planted_references = self.planted_references.scatter(drawn, frame["reference"])
            source, target = process.ENDS[channel]
            store.add(
                channel,
                process.as_events(
                    frame["timestamp"].to_numpy(),
                    pop.index(source, frame["source"]),
                    pop.index(target, frame["target"]),
                    frame["amount"].to_numpy(),
                    frame["quantity"].to_numpy(),
                    made=-1 - drawn,
                    scheduled=frame["scheduled"].to_numpy(),
                ),
            )
        # Which event each gets its number from: its own, and the planted one it refers to.
        self.planted_numbers = np.empty(planted, dtype=np.int64)
        follows = self.planted_references.str.strip_prefix(patterns.PLANTED_ID).cast(pl.Int64, strict=False)
        self.planted_follows = follows.fill_null(-1).to_numpy()
        # The number of every ordinary order and shipment, plus one; 0 is one that is not in the graph.
        self.numbers = {channel: np.zeros(len(placed), dtype=np.uint32) for channel in (process.ORDERS, process.SHIPS)}

    def days(self) -> Iterator[dict[str, pl.DataFrame]]:
        """Each day's events per channel, in time order, numbered in time order across channels.

        ``event_id`` carries the rank in time across every channel, and each
        channel's rows are in that order, so a row's place in its file says nothing
        about whether it was injected. The same convention as the other two packs.
        The days are worked on in parallel: how many events come before a day is
        known from the counts. An event refers to earlier ones by their numbers, so
        a day is written once every day before it is numbered.
        """
        pop, store = self.pop, self.store
        total = sum(store.count(channel) for channel in CHANNELS)
        before = np.cumsum(total) - total
        threads = max(1, min(THREADS, ROWS_IN_FLIGHT // max(1, int(total.max()))))

        numbered = [threading.Event() for _ in range(store.days)]

        def day_numbers(day: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
            out = []
            for channel, events, _, at in store.in_time_order(day, CHANNELS):
                numbers = before[day] + at
                made = events["made"]
                self.planted_numbers[-1 - made[made < 0]] = numbers[made < 0]
                if channel in self.numbers:
                    self.numbers[channel][made[made >= 0]] = numbers[made >= 0] + 1
                out.append((channel, events, numbers))
            return out

        def day_tables(day: int) -> dict[str, pl.DataFrame]:
            try:
                found = day_numbers(day)
            finally:
                numbered[day].set()  # whatever happened, or the days after it would wait for ever
            for earlier in numbered[:day]:
                earlier.wait()
            out = {}
            for channel, events, numbers in found:
                source, target = process.ENDS[channel]
                out[channel] = pl.DataFrame(
                    {
                        "source": pop.ids[source].gather(events["source"]),
                        "target": pop.ids[target].gather(events["target"]),
                        "event_id": _event_ids(numbers),
                        "timestamp": pl.Series(events["stamp"].astype("datetime64[us]")),
                        "amount": events["amount"].copy(),
                        "quantity": events["quantity"].astype(np.int64),
                        "reference": self._references(channel, events),
                        "scheduled": events["scheduled"].copy(),
                    }
                )
            return out

        return in_order(day_tables, range(store.days), threads)

    def _references(self, channel: str, events: np.ndarray) -> pl.Series:
        """What each event refers to: an order its product, a shipment its order, an invoice its shipment.

        An invoice with no shipment behind it quotes the order or nothing, half and half: it is
        for a service or for tooling, and some of those are ordered and some are not. Planted
        invoices with no goods do the same.
        """
        made = events["made"]
        planted = np.flatnonzero(made < 0)
        ordinary = np.maximum(made, 0)
        if channel == process.ORDERS:
            reference = self.pop.ids["Product"].gather(events["product"])
        elif channel in (process.SHIPS, process.INVOICES):
            follows = self.numbers[process.ORDERS][ordinary]
            if channel == process.INVOICES:
                shipment = self.numbers[process.SHIPS][ordinary]
                follows = np.where(shipment > 0, shipment, np.where(ordinary % 2, follows, 0))
            reference = _event_ids(follows.astype(np.int64) - 1)
        else:
            reference = pl.repeat("", len(events), dtype=pl.String, eager=True)
        if len(planted):
            drawn = -1 - made[planted]
            follows = self.planted_follows[drawn]
            said = np.where(follows >= 0, self.planted_numbers[follows], -1)
            named = self.planted_references.gather(drawn).set(pl.Series(follows >= 0), None)
            reference = reference.scatter(planted, named.fill_null(_event_ids(said)))
        return reference

    def truth(self) -> dict[str, pl.DataFrame]:
        """What was planted. Only complete once every day has been asked for."""
        injection, pop = self.injection, self.pop
        return {
            "patterns": _patterns_frame(injection, pop),
            "suppliers": _members_frame(injection, pop),
            "events": self._labelled(),
            "region": _latent_frame(self.latent, entities.REGION),
            "category": _latent_frame(self.latent, entities.CATEGORY),
        }

    def _labelled(self) -> pl.DataFrame:
        """Every planted event, by the number it has in the graph, and the pattern it belongs to."""
        by_pattern = {p.pattern_id: p for p in self.injection.patterns}
        members = [p for channel in self.planted for p in self.injection.events[channel]["pattern_id"]]
        numbers = np.concatenate([self.planted_numbers[drawn] for drawn in self.planted.values()] or [np.empty(0)])
        return pl.DataFrame(
            {
                "event_id": _event_ids(numbers.astype(np.int64)),
                "pattern_id": members,
                "play": [by_pattern[p].play for p in members],
                "is_fraud": [by_pattern[p].is_fraud for p in members],
            },
            schema={"event_id": pl.String, "pattern_id": pl.String, "play": pl.String, "is_fraud": pl.Boolean},
        )

    def manifest(self, node_counts: dict[str, int], edge_counts: dict[str, int]) -> Manifest:
        return Manifest(
            schema_name="supply_chain",
            schema_digest=self.schema.digest(),
            seed=self.seed,
            shard_size=self.shard_size,
            graphfaker_version=__version__,
            created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            node_counts=node_counts,
            edge_counts=edge_counts,
            extra={"supply_chain": self.config.model_dump(mode="json")},
        )


# ------------------------------------------------------------------ helpers


def _pattern_windows(injection: patterns.Injection, n_suppliers: int) -> tuple[np.ndarray, np.ndarray]:
    """When each supplier's pattern was running, in microseconds. Everyone else's window is empty.

    Members in several patterns take the widest span, which is the
    conservative reading: they were busy for all of it.
    """
    starts = np.full(n_suppliers, np.iinfo(np.int64).max)
    ends = np.full(n_suppliers, np.iinfo(np.int64).min)
    for pattern in injection.patterns:
        if pattern.start is None or pattern.end is None:
            continue
        start, end = (int(stamp.astype("datetime64[us]").astype(np.int64)) for stamp in (pattern.start, pattern.end))
        for index in pattern.roles:
            starts[index], ends[index] = min(starts[index], start), max(ends[index], end)
    return starts, ends


def _planted_on(pop: process.Population, injection: patterns.Injection) -> np.ndarray:
    """How many planted events each supplier is an end of."""
    count = np.zeros(pop.n_suppliers)
    for channel, frame in injection.events.items():
        for end, label in zip((SOURCE, "target"), process.ENDS[channel]):
            if label == "Supplier":
                count += np.bincount(pop.index("Supplier", frame[end]), minlength=pop.n_suppliers)
    return count


def _group_structure(
    pop: process.Population, subcontracts: pl.DataFrame | None
) -> tuple[np.ndarray, dict[int, list[int]]]:
    """Who trades with whom, as a member list and an adjacency map.

    A circle of invoices between parties with no trading relationship is not
    a kiting ring, it is a data error, and it is also trivially detectable by
    counting partners. Both the ring and the consignment loop that imitates
    it are drawn along relationships that already exist.
    """
    if subcontracts is None or subcontracts.height == 0:
        return np.empty(0, dtype=np.int64), {}
    sources = pop.index("Supplier", subcontracts[SOURCE])
    targets = pop.index("Supplier", subcontracts["target"])
    neighbours: dict[int, list[int]] = {}
    for source, target in zip(sources.tolist(), targets.tolist(), strict=False):
        neighbours.setdefault(int(source), []).append(int(target))
        neighbours.setdefault(int(target), []).append(int(source))
    members = np.unique(np.concatenate([sources, targets])) if len(sources) else np.empty(0, dtype=np.int64)
    return members, neighbours


def _event_ids(numbers: np.ndarray) -> pl.Series:
    """``evt_`` and the number, or nothing where it is negative."""
    ids = "evt_" + pl.Series(numbers).cast(pl.String)
    return ids if (numbers >= 0).all() else ids.set(pl.Series(numbers < 0), "")


def _onboarding(pop: process.Population, injection: patterns.Injection) -> dict[int, np.datetime64]:
    """The day each new supplier is put on the books: what its play says, but no later than the
    first thing planted on it. It may be in another play, or be sent an order while it invoices."""
    opened = {index: day.astype("datetime64[D]") for index, day in injection.fresh_suppliers.items()}
    for channel, frame in injection.events.items():
        for end, label in zip((SOURCE, "target"), process.ENDS[channel]):
            if label != "Supplier" or not opened:
                continue
            first = frame.group_by(end).agg(pl.col("timestamp").min())
            days = first["timestamp"].to_numpy().astype("datetime64[D]")
            for index, day in zip(pop.index("Supplier", first[end]).tolist(), days):
                if index in opened:
                    opened[index] = min(opened[index], day)
    return opened


def _apply_fresh_suppliers(
    suppliers: pl.DataFrame, pop: process.Population, opened: dict[int, np.datetime64]
) -> pl.DataFrame:
    """A shell supplier appears on the books just before it starts invoicing."""
    if not opened:
        return suppliers
    order = sorted(opened)
    fresh = pl.DataFrame(
        {
            ID: [str(pop.ids["Supplier"][i]) for i in order],
            "onboarded": [process.to_date(opened[i]) for i in order],
        }
    ).with_columns(pl.col("onboarded").cast(pl.Date))
    return (
        suppliers.join(fresh, on=ID, how="left")
        .with_columns(pl.coalesce(["onboarded", "onboarded_at"]).alias("onboarded_at"))
        .drop("onboarded")
    )


def _latent_frame(latent: dict, name: str) -> pl.DataFrame:
    return pl.DataFrame([{"group": g, **v} for g, v in enumerate(latent[name].values)])


def _patterns_frame(injection: patterns.Injection, pop: process.Population) -> pl.DataFrame:
    rows = [
        {
            "pattern_id": p.pattern_id,
            "play": p.play,
            "is_fraud": p.is_fraud,
            "n_suppliers": len(p.roles),
            "n_events": p.n_events,
            "plant": str(pop.ids["Plant"][p.extra["plant"]]) if "plant" in p.extra else None,
            "start": p.start.astype("datetime64[us]").item() if p.start is not None else None,
            "end": p.end.astype("datetime64[us]").item() if p.end is not None else None,
            "suppliers": [str(pop.ids["Supplier"][i]) for i in p.roles],
            "roles": [p.roles[i] for i in p.roles],
        }
        for p in injection.patterns
    ]
    if not rows:
        return pl.DataFrame(
            {
                "pattern_id": pl.Series([], dtype=pl.String),
                "play": pl.Series([], dtype=pl.String),
                "is_fraud": pl.Series([], dtype=pl.Boolean),
                "n_suppliers": pl.Series([], dtype=pl.Int64),
                "n_events": pl.Series([], dtype=pl.Int64),
                "plant": pl.Series([], dtype=pl.String),
                "start": pl.Series([], dtype=pl.Datetime("us")),
                "end": pl.Series([], dtype=pl.Datetime("us")),
                "suppliers": pl.Series([], dtype=pl.List(pl.String)),
                "roles": pl.Series([], dtype=pl.List(pl.String)),
            }
        )
    return pl.DataFrame(rows).with_columns(
        pl.col("start").cast(pl.Datetime("us")), pl.col("end").cast(pl.Datetime("us"))
    )


def _members_frame(injection: patterns.Injection, pop: process.Population) -> pl.DataFrame:
    rows = [
        {
            "supplier_id": str(pop.ids["Supplier"][index]),
            "pattern_id": p.pattern_id,
            "play": p.play,
            "role": role,
            "is_fraud": p.is_fraud,
        }
        for p in injection.patterns
        for index, role in p.roles.items()
    ]
    if not rows:
        return pl.DataFrame(
            {
                "supplier_id": pl.Series([], dtype=pl.String),
                "pattern_id": pl.Series([], dtype=pl.String),
                "play": pl.Series([], dtype=pl.String),
                "role": pl.Series([], dtype=pl.String),
                "is_fraud": pl.Series([], dtype=pl.Boolean),
            }
        )
    return pl.DataFrame(rows)
