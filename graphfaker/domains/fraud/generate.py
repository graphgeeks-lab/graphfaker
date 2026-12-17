"""Assemble a fraud graph: entities, legitimate process, injected patterns,
truth, manifest."""

from __future__ import annotations

import datetime as dt
import shutil
import tempfile
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from graphfaker.backends.tables import ID, GraphTables, ParquetAppender, write_parquet
from graphfaker.domains.fraud import entities, process, typologies
from graphfaker.domains.fraud.config import FraudConfig
from graphfaker.engine.events import DAY_US, EVENT, THREADS, EventStore, in_order
from graphfaker.engine.run import GraphRun, Manifest, clear_stale_tables
from graphfaker.engine.sampling import DEFAULT_SHARD_SIZE
from graphfaker.engine.seeding import Streams
from graphfaker.logger import logger

#: Rough transactions per pattern, used to reserve budget before injection.
TRANSACTIONS_PER_PATTERN = 18

TX_COLUMNS = ["source", "target", "tx_id", "timestamp", "amount", "memo", "recurring"]
#: Where each channel's money lands.
TARGETS = {process.PAYS: "merchant", process.TRANSFERS: "account", process.WIRES: "counterparty"}
#: Transactions written out as text at once. It bounds how many days are in flight, and with them
#: the memory: a row is about 200 bytes while it is being sorted and written out.
ROWS_IN_FLIGHT = 16_000_000


def generate(
    config: FraudConfig | None = None,
    seed: int | None = None,
    shard_size: int = DEFAULT_SHARD_SIZE,
    workers: int = 1,
    **overrides,
) -> GraphRun:
    """Generate the fraud graph.

    Args:
        config: A :class:`FraudConfig`; keyword overrides build one.
        seed: Reproducible for a given seed and shard size.
        workers: Processes for entity sampling; does not affect the result.
    """
    config = FraudConfig(**{**(config.model_dump() if config else {}), **overrides})
    bank = _Bank(config, seed, shard_size, workers)
    tables, uses = bank.entities(None)
    links = {"OWNS": entities.owns_edges(tables["Account"]), "USES": uses}
    nodes = {name: bank.finished(name, table) for name, table in tables.items()}
    del tables
    bank.transactions(None)
    parts: dict[str, list[pl.DataFrame]] = {channel: [] for channel in process.CHANNELS}
    for day in bank.days():
        for channel, frame in day.items():
            parts[channel].append(frame)
    del bank.store  # the same events as numbers
    edges = {**links, **{channel: _joined(frames) for channel, frames in parts.items()}}
    truth = bank.truth()
    manifest = bank.manifest({k: f.height for k, f in nodes.items()}, {k: f.height for k, f in edges.items()})
    return GraphRun(schema=bank.schema, tables=GraphTables(nodes=nodes, edges=edges), manifest=manifest, truth=truth)


def generate_to(
    directory: str | Path,
    config: FraudConfig | None = None,
    seed: int | None = None,
    shard_size: int = DEFAULT_SHARD_SIZE,
    workers: int = 1,
    force: bool = False,
    **overrides,
) -> Manifest:
    """Generate the fraud graph straight to ``directory``, for banks that do not fit in memory.

    The data is what ``generate(...).write(directory)`` gives for the same arguments. The
    transactions wait on disk as numbers, about 26 bytes each, in a folder inside ``directory``
    that is removed at the end, and are written out a few days at a time.
    """
    config = FraudConfig(**{**(config.model_dump() if config else {}), **overrides})
    bank = _Bank(config, seed, shard_size, workers)
    root = Path(directory)
    names = {"nodes": {n.name for n in bank.schema.nodes}, "edges": {"OWNS", "USES", *process.CHANNELS}, "truth": set(TRUTH)}
    clear_stale_tables(root, names, force=force)
    for folder in names:
        (root / folder).mkdir(parents=True, exist_ok=True)
    needed = config.num_transactions * EVENT.itemsize
    if shutil.disk_usage(root).free < needed:
        raise OSError(f"{root} needs at least {needed / 1e9:.0f} GB free to hold the transactions while they are sorted")

    with tempfile.TemporaryDirectory(dir=root, prefix=".events-") as waiting:
        nodes, uses = bank.entities(Path(waiting))
        counts = {"nodes": {k: f.height for k, f in nodes.items()}, "edges": {"OWNS": nodes["Account"].height, "USES": uses.height}}
        write_parquet(uses, root / "edges" / "USES.parquet")
        del uses
        write_parquet(entities.owns_edges(nodes["Account"]), root / "edges" / "OWNS.parquet")
        for name in sorted(nodes):  # accounts before customers, whose text has to be read back
            write_parquet(bank.finished(name, nodes.pop(name)), root / "nodes" / f"{name}.parquet")
        bank.transactions(Path(waiting))
        with ParquetAppender(root / "edges", process.CHANNELS) as files:
            for day in bank.days():
                files.write(day)
        counts["edges"].update(files.rows)
    for name, frame in bank.truth().items():
        write_parquet(frame, root / "truth" / f"{name}.parquet")
    bank.schema.to_yaml(root / "schema.yaml")
    manifest = bank.manifest(counts["nodes"], counts["edges"])
    manifest.write(root / "manifest.json")
    return manifest


#: What building a bank reads of the two node tables that are mostly text.
READ_COLUMNS = {
    "Customer": [ID, "segment", "log_income", "activity", entities.REGION],
    "Device": [ID],
}

#: The truth tables a run writes.
TRUTH = ("patterns", "accounts", "transactions", "region")


class _Bank:
    """One run, in the order its random streams are drawn: entities, then transactions, then days.

    Where the result goes is the caller's business, which is what lets :func:`generate` and
    :func:`generate_to` give the same bank.
    """

    def __init__(self, config: FraudConfig, seed: int | None, shard_size: int, workers: int):
        self.config, self.seed, self.shard_size, self.workers = config, seed, shard_size, workers
        self.schema = entities.schema(config)
        self.root = Streams.root(seed)
        self.node_streams, process_streams, self.pattern_streams = self.root.spawn(3)
        self.rng = process_streams.rng
        self._aside: dict[str, tuple[Path, list[str]]] = {}

    def entities(self, directory: Path | None) -> tuple[dict[str, pl.DataFrame], pl.DataFrame]:
        """The node tables, each to be :meth:`finished`, and who uses which device. Given
        ``directory``, text that is only passed through waits there."""
        config, rng = self.config, self.rng
        keep = None if directory is None else partial(self._put_aside, directory)
        tables, self.latent = entities.build_nodes(config, self.node_streams, self.shard_size, self.workers, keep)
        tables["Account"] = entities.add_account_dates(tables["Account"], config, rng)
        uses, tables["Device"] = entities.uses_edges(tables["Customer"], tables["Device"], config, rng)
        logger.info("fraud: %d customers, %d accounts, %d merchants", tables["Customer"].height, tables["Account"].height, tables["Merchant"].height)

        # Patterns before the legitimate process: they decide which accounts are stripped or
        # opened late, and the process applies that as it goes.
        pop = self.pop = process.population(tables, config)
        self.merchants = process.MerchantIndex(pop)
        self.contacts = process.build_contacts(rng, pop, pop.account_weight + 1e-9)
        injection = self.injection = typologies.inject(
            self.pattern_streams.rng, pop, config, self.merchants, tables["Customer"].height, tables["Device"].height
        )
        logger.info("fraud: %d patterns, %d transactions", len(injection.patterns), sum(f.height for f in injection.transactions.values()))

        # Side effects of patterns on entities, and the honest customers who look the same. Both
        # have their own streams, spawned after the others and at every setting, so
        # ``attribute_blend`` moves nothing but fraud accounts' attributes.
        attribute_streams, honest_streams = self.root.spawn(2)
        honest_rng = honest_streams.rng
        first_planted = _first_planted(injection)
        self.opened_late = _honest_openings(pop, first_planted, config, honest_rng)
        for account, day in injection.fresh_accounts.items():
            # A mule may already be in another pattern: it opened in time for that one.
            self.opened_late[account] = min(day, first_planted.get(str(pop.account_ids[account]), day))
        tables["Account"] = _apply_openings(tables["Account"], self.opened_late)
        if config.profile.attribute_blend < 1.0:
            tables["Account"] = _apply_risk_profile(
                tables["Account"], injection, config, attribute_streams.rng, self.opened_late
            )
        phone, address, household_links = entities.add_households(tables["Customer"], uses, honest_rng)
        for source in (phone, address):
            _identity_overrides(source, injection)
        public_links = entities.public_device_links(tables["Customer"], tables["Device"], honest_rng)
        links = np.concatenate(
            [np.array(group, dtype=np.int64).reshape(-1, 2) for group in (household_links, public_links, injection.shared_devices)]
        )
        uses = _add_device_links(uses, tables, links, config, honest_rng)
        self._moves = {"phone": phone, "street": address, "city": address}
        self.described = {"patterns": _patterns_frame(injection, pop), "accounts": _accounts_frame(injection, pop)}
        pop.forget_entities()
        return tables, uses

    def finished(self, name: str, table: pl.DataFrame) -> pl.DataFrame:
        """A node table with the columns put aside back in place, and shared homes applied."""
        if name in self._aside:
            path, columns = self._aside.pop(name)
            table = table.hstack(pl.read_ipc(path, memory_map=False)).select(columns)
            path.unlink()
        if name == "Customer":
            table = table.with_columns(table[column].gather(source) for column, source in self._moves.items())
            self._moves.clear()
        return table

    def _put_aside(self, directory: Path, name: str, table: pl.DataFrame) -> pl.DataFrame:
        """Keep the text nothing reads until the end (names, addresses, fingerprints) on disk."""
        needed = READ_COLUMNS.get(name)
        if needed is None:
            return table
        path = directory / f"{name}.arrow"
        table.drop(needed).write_ipc(path)
        self._aside[name] = (path, table.columns + (["first_seen"] if name == "Device" else []))
        return table.select(needed)

    def transactions(self, directory: Path | None) -> None:
        """Draw every transaction and file it by day, in memory or in ``directory``."""
        config, pop = self.config, self.pop
        store = self.store = EventStore(pop.period_start, pop.period_days, directory)
        stripped = np.zeros(pop.n_accounts, dtype=bool)
        stripped[list(self.injection.stripped_accounts)] = True
        # An account cannot have been transacting before it existed; drop the
        # ordinary activity that predates its opening.
        opened = np.full(pop.n_accounts, np.iinfo(np.int32).min, dtype=np.int32)
        for account, day in self.opened_late.items():
            opened[account] = day.astype("datetime64[D]").astype(np.int64)

        def emit(channel: str, events: np.ndarray) -> int:
            day = (events["stamp"] // DAY_US).astype(np.int32)
            ends = ("source", "target") if channel == process.TRANSFERS else ("source",)
            stands = np.ones(len(events), dtype=bool)
            for end in ends:
                stands &= ~stripped[events[end]] & (day >= opened[events[end]])
            events = events if stands.all() else events[stands]
            store.add(channel, events)
            return len(events)

        # The process works a block of accounts at a time, so what is in flight is bounded.
        budget = max(0, config.num_transactions - config.num_patterns * TRANSACTIONS_PER_PATTERN)
        process.legitimate_transactions(self.rng, pop, budget, emit, self.contacts, self.merchants)
        logger.info("fraud: %d legitimate transactions", sum(int(store.count(channel).sum()) for channel in process.CHANNELS))
        del self.contacts, self.merchants
        pop.forget_activity()

        self.memos = list(process.MEMOS)
        self.planted: dict[str, tuple[pl.Series, np.ndarray]] = {}
        for channel in process.CHANNELS:
            frame = self.injection.transactions.get(channel)
            if frame is None or not frame.height:
                continue
            self.memos.extend(m for m in frame["memo"].unique().sort().to_list() if m not in self.memos)
            place = {memo: i for i, memo in enumerate(self.memos)}
            events = np.empty(frame.height, dtype=EVENT)
            events["source"] = pop.positions("account", frame["source"])
            events["target"] = pop.positions(TARGETS[channel], frame["target"])
            events["amount"] = frame["amount"].to_numpy()
            events["stamp"] = frame["timestamp"].cast(pl.Datetime("us")).to_physical().to_numpy()
            events["memo"] = [place[memo] for memo in frame["memo"]]
            events["recurring"] = frame["recurring"].to_numpy()
            store.add(channel, events)
            self.planted[channel] = (frame["pattern_id"], np.argsort(store.day_of(events), kind="stable"))
        self.numbers = {channel: np.empty(len(ids), dtype=np.int64) for channel, (ids, _) in self.planted.items()}

    def days(self) -> Iterator[dict[str, pl.DataFrame]]:
        """Each day's transactions per channel, in time order, numbered in time order across channels.

        The days are worked on in parallel: how many transactions come before a day is known from
        the counts. Left in the order they were made, the planted ones would be the last rows of
        every file.
        """
        counts = {channel: self.store.count(channel) for channel in process.CHANNELS}
        total = sum(counts.values())
        before = np.cumsum(total) - total
        planted_before = {
            channel: np.concatenate([[0], np.cumsum(np.bincount(self._planted_days(channel), minlength=self.store.days))])
            for channel in self.planted
        }
        busiest = max(1, int(total.max()))
        threads = max(1, min(THREADS, ROWS_IN_FLIGHT // busiest))
        memos = pl.Series(self.memos, dtype=pl.String)

        def day_tables(day: int) -> dict[str, pl.DataFrame]:
            blocks = {channel: self.store.day(channel, day) for channel in process.CHANNELS}
            # Ties in time keep channel order, then the order they were made in.
            order = np.argsort(np.concatenate([block["stamp"] for block in blocks.values()]), kind="stable")
            out, first = {}, 0
            for channel, block in blocks.items():
                if not len(block):
                    continue
                at = np.flatnonzero((order >= first) & (order < first + len(block)))
                rows = order[at] - first
                first += len(block)
                numbers = before[day] + at
                if channel in self.planted:
                    # The planted events were filed last, so they are the last rows of the block.
                    lo, hi = planted_before[channel][day], planted_before[channel][day + 1]
                    number_of = np.empty(len(block), dtype=np.int64)
                    number_of[rows] = numbers
                    self.numbers[channel][self.planted[channel][1][lo:hi]] = number_of[len(block) - (hi - lo) :]
                block = block[rows]
                out[channel] = pl.DataFrame(
                    {
                        "source": self.pop.ids("account", block["source"]),
                        "target": self.pop.ids(TARGETS[channel], block["target"]),
                        "tx_id": "tx_" + pl.Series(numbers).cast(pl.String),
                        "timestamp": pl.Series(block["stamp"].astype("datetime64[us]")),
                        "amount": block["amount"].copy(),
                        "memo": memos.gather(block["memo"].astype(np.uint32)),
                        "recurring": block["recurring"].copy(),
                    }
                )
            return out

        return in_order(day_tables, range(self.store.days), threads)

    def _planted_days(self, channel: str) -> np.ndarray:
        stamps = self.injection.transactions[channel]["timestamp"].cast(pl.Datetime("us")).to_physical().to_numpy()
        return self.store.day_of(stamps)

    def truth(self) -> dict[str, pl.DataFrame]:
        """What was planted. Only complete once every day has been asked for."""
        by_pattern = {p.pattern_id: p for p in self.injection.patterns}
        labelled = [
            pl.DataFrame({"tx_id": "tx_" + pl.Series(self.numbers[channel]).cast(pl.String), "pattern_id": ids})
            for channel, (ids, _) in self.planted.items()
        ]
        planted = pl.concat(labelled) if labelled else pl.DataFrame({"tx_id": [], "pattern_id": []}, schema={"tx_id": pl.String, "pattern_id": pl.String})
        return {
            **self.described,
            "transactions": planted.with_columns(
                pl.col("pattern_id").map_elements(lambda p: by_pattern[p].typology, return_dtype=pl.String).alias("typology"),
                pl.col("pattern_id").map_elements(lambda p: by_pattern[p].is_fraud, return_dtype=pl.Boolean).alias("is_fraud"),
            ),
            "region": pl.DataFrame([{"group": g, **v} for g, v in enumerate(self.latent[entities.REGION].values)]),
        }

    def manifest(self, node_counts: dict[str, int], edge_counts: dict[str, int]) -> Manifest:
        from graphfaker import __version__

        return Manifest(
            schema_name="fraud",
            schema_digest=self.schema.digest(),
            seed=self.seed,
            shard_size=self.shard_size,
            graphfaker_version=__version__,
            created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            node_counts=node_counts,
            edge_counts=edge_counts,
            extra={"fraud": self.config.model_dump(mode="json")},
        )


# ------------------------------------------------------------------ helpers


def _joined(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """The frames as one, a column at a time, so the second copy in memory is one column."""
    if not frames:
        return pl.DataFrame({c: [] for c in TX_COLUMNS})
    columns = pl.concat(frames, rechunk=False).get_columns()
    frames.clear()
    for i in range(len(columns)):
        columns[i] = columns[i].rechunk()
    return pl.DataFrame(columns)


def _first_planted(injection: typologies.Injection) -> dict[str, np.datetime64]:
    """The day of each account's first planted transaction."""
    first: dict[str, np.datetime64] = {}
    for frame in injection.transactions.values():
        for end in ("source", "target"):
            for account, ts in frame.group_by(end).agg(pl.col("timestamp").min()).iter_rows():
                day = np.datetime64(ts, "D")
                first[account] = min(day, first.get(account, day))
    return first


def _honest_openings(
    pop: process.Population, first_planted: dict[str, np.datetime64], config: FraudConfig, rng: np.random.Generator
) -> dict[int, np.datetime64]:
    """Accounts that open during the period for ordinary reasons.

    Drawn from every account, in a pattern or not: leaving pattern accounts out would make a
    late opening a sign of innocence. An account with planted transactions opens no later than
    the day of its first one, and one whose first falls on the first day is left as it was.
    """
    start = np.datetime64(config.period_start, "D")
    open_accounts = np.flatnonzero(~pop.account_status.is_("closed"))
    share = min(1.0, entities.NEW_ACCOUNTS_PER_DAY * config.period_days)
    chosen = np.sort(rng.choice(open_accounts, size=round(len(open_accounts) * share), replace=False))
    days = rng.random(len(chosen))
    out: dict[int, np.datetime64] = {}
    for idx, u in zip(chosen.tolist(), days.tolist()):
        latest = config.period_days - 1
        planted = first_planted.get(str(pop.account_ids[idx]))
        if planted is not None:
            latest = min(latest, int((planted - start).astype(int)))
            if latest <= 0:
                continue
        out[idx] = start + np.timedelta64(int(u * (latest + 1)), "D")
    return out


def _apply_openings(accounts: pl.DataFrame, opened_late: dict[int, np.datetime64]) -> pl.DataFrame:
    if not opened_late:
        return accounts
    opened = accounts["opened_at"].to_numpy().astype("datetime64[D]")
    for idx, day in opened_late.items():
        opened[idx] = day
    return accounts.with_columns(pl.Series("opened_at", opened))


def _apply_risk_profile(
    accounts: pl.DataFrame,
    injection: typologies.Injection,
    config: FraudConfig,
    rng: np.random.Generator,
    opened_late: dict[int, np.datetime64],
) -> pl.DataFrame:
    """Give each fraud account the risk profile with probability ``1 - attribute_blend``.

    Decoys keep ordinary attributes: they are not fraud. Accounts that
    opened during the period keep that opening date.
    """
    members = np.array(sorted({idx for p in injection.patterns if p.is_fraud for idx in p.roles}), dtype=np.int64)
    if members.size == 0:
        return accounts
    chosen = members[rng.random(members.size) >= config.profile.attribute_blend]
    if chosen.size == 0:
        return accounts
    risk = entities.RISK_PROFILE
    ages = rng.exponential(scale=risk["age_days"], size=chosen.size).astype(np.int64) + 1
    types = rng.choice(list(risk["account_type"]), size=chosen.size, p=_weights(risk["account_type"]))
    statuses = rng.choice(list(risk["status"]), size=chosen.size, p=_weights(risk["status"]))
    mu, sigma = risk["balance_log_shift"]
    shrink = rng.lognormal(mean=mu, sigma=sigma, size=chosen.size)

    opened = accounts["opened_at"].to_list()
    account_type = accounts["account_type"].to_list()
    status = accounts["status"].to_list()
    balance = accounts["balance"].to_list()
    for k, idx in enumerate(chosen.tolist()):
        if idx not in opened_late:
            opened[idx] = config.period_start - dt.timedelta(days=int(ages[k]))
        account_type[idx] = str(types[k])
        status[idx] = str(statuses[k])
        balance[idx] = round(float(balance[idx]) * float(shrink[k]), 2)
    return accounts.with_columns(
        pl.Series("opened_at", opened, dtype=pl.Date),
        pl.Series("account_type", account_type, dtype=accounts["account_type"].dtype),
        pl.Series("status", status, dtype=accounts["status"].dtype),
        pl.Series("balance", balance, dtype=accounts["balance"].dtype),
    )


def _weights(table: dict[str, float]) -> np.ndarray:
    w = np.array(list(table.values()), dtype=np.float64)
    return w / w.sum()


def _identity_overrides(source: np.ndarray, injection: typologies.Injection) -> None:
    """Synthetic identities have the phone, street and city of their template."""
    for idx, override in injection.customer_overrides.items():
        source[idx] = source[override["template"]]  # a template may be a copy itself


def _add_device_links(
    uses: pl.DataFrame, tables, links: np.ndarray, config: FraudConfig, rng: np.random.Generator
) -> pl.DataFrame:
    """Add (customer, device) links, honest and guilty alike, to ``uses``, and write out the ids.

    Each is first seen on a day between the device's own first use and the period, whoever
    added it, and the rows are sorted by customer, so neither the date nor the row says why
    a link is there.
    """
    if len(links):
        device_first = tables["Device"]["first_seen"].gather(links[:, 1]).to_numpy().astype("datetime64[D]")
        gap = (np.datetime64(config.period_start, "D") - device_first).astype(np.int64)
        first_seen = device_first + (rng.random(len(links)) * gap).astype("timedelta64[D]")
        extra = pl.DataFrame(
            {"source": links[:, 0].astype(np.int32), "target": links[:, 1].astype(np.int32), "first_seen": first_seen}
        )
        # The first link between a customer and a device wins, as before.
        uses = pl.concat([uses, extra]).unique(["source", "target"], keep="first", maintain_order=True)
    uses = uses.sort("source", "first_seen")
    target = tables["Device"][ID].gather(uses["target"])
    # Two devices first seen on one day go by their ids. Few do, so only those are compared as text.
    again = uses.select(pl.struct("source", "first_seen").rle_id())["source"]
    tied = again.is_duplicated().arg_true()
    if len(tied):
        ordered = pl.DataFrame({"home": again.gather(tied), "target": target.gather(tied)}).sort("home", "target")
        target = target.scatter(tied, ordered["target"])
    return pl.DataFrame(
        {"source": tables["Customer"][ID].gather(uses["source"]), "target": target, "first_seen": uses["first_seen"]}
    )


def _patterns_frame(injection: typologies.Injection, pop: process.Population) -> pl.DataFrame:
    rows = []
    for p in injection.patterns:
        rows.append(
            {
                "pattern_id": p.pattern_id,
                "typology": p.typology,
                "is_fraud": p.is_fraud,
                "n_accounts": len(p.roles),
                "n_transactions": p.n_transactions,
                "start": p.start.astype("datetime64[us]").item() if p.start is not None else None,
                "end": p.end.astype("datetime64[us]").item() if p.end is not None else None,
                "accounts": [str(pop.account_ids[i]) for i in p.roles],
                "roles": list(p.roles.values()),
            }
        )
    return pl.DataFrame(rows)


def _accounts_frame(injection: typologies.Injection, pop: process.Population) -> pl.DataFrame:
    rows = [
        {
            "account_id": str(pop.account_ids[idx]),
            "pattern_id": p.pattern_id,
            "typology": p.typology,
            "role": role,
            "is_fraud": p.is_fraud,
        }
        for p in injection.patterns
        for idx, role in p.roles.items()
    ]
    return pl.DataFrame(rows) if rows else pl.DataFrame({"account_id": [], "pattern_id": [], "typology": [], "role": [], "is_fraud": []})
