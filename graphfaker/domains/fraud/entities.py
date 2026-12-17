"""Entities of the fraud pack: customers, accounts, merchants, devices,
counterparties, and the structural edges between them (OWNS, USES).

Attributes are declared as schema node types and drawn by the generic
engine, so the same samplers, latent factors and sharding apply. The
structural edges are built vectorised on top, including the innocent
device-sharing collisions (households) that guilty sharing has to hide in.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from graphfaker.backends.tables import ID
from graphfaker.domains.fraud.config import FraudConfig
from graphfaker.engine.run import node_pool
from graphfaker.engine.sampling import sample_latent, sample_nodes
from graphfaker.engine.seeding import Streams
from graphfaker.schema import (
    CategorySampler,
    ConstantSampler,
    FakerSampler,
    ForeignKeySampler,
    GaussianSampler,
    GraphSchema,
    LatentFactor,
    LognormalSampler,
    NodeType,
    UniformTopology,
)

REGION = "region"

#: Merchant categories with the log-normal amount profile of a purchase there
#: and whether a customer tends to pay them on a schedule.
MERCHANT_CATEGORIES: dict[str, tuple[float, float, bool]] = {
    # category: (mu, sigma, recurring)
    "grocery": (4.0, 0.5, False),
    "restaurant": (3.6, 0.6, False),
    "fuel": (3.9, 0.35, False),
    "retail": (4.2, 0.9, False),
    "electronics": (5.8, 0.7, False),
    "travel": (6.0, 0.8, False),
    "healthcare": (4.8, 0.9, False),
    "entertainment": (3.5, 0.6, False),
    "utilities": (4.9, 0.4, True),
    "rent": (7.2, 0.3, True),
    "subscription": (2.5, 0.4, True),
}
MERCHANT_WEIGHTS = [12, 14, 6, 14, 3, 3, 5, 6, 8, 10, 12]

ACCOUNT_TYPES = ["checking", "savings", "business", "credit"]
ACCOUNT_TYPE_WEIGHTS = [55, 25, 8, 12]
#: Relative transaction rate by account type.
ACCOUNT_ACTIVITY = {"checking": 1.0, "savings": 0.15, "business": 2.5, "credit": 0.8}
STATUS_ACTIVITY = {"active": 1.0, "dormant": 0.05, "closed": 0.0}

#: What a fraud account looks like when ``attribute_blend`` gives it a risk
#: profile: opened recently (days before the period, exponential), mostly
#: checking or business, often dormant, and holding a fraction of a normal
#: balance (a lognormal multiplier). Transaction rates are set before
#: patterns are injected, so these change how an account looks, not what it does.
RISK_PROFILE = {
    "age_days": 45.0,
    "account_type": {"checking": 50, "savings": 5, "business": 35, "credit": 10},
    "status": {"active": 70, "dormant": 25, "closed": 5},
    "balance_log_shift": (-2.0, 0.7),
}

#: Share of devices used by a second customer in the same region: households,
#: shared family tablets. This is the innocent collision rate guilty sharing
#: must be distinguishable from.
HOUSEHOLD_SHARE_RATE = 0.06

# The next rates are assumptions, not measurements. They exist so that a trait a pattern leaves
# behind (a new account, a shared address, a crowded device) is mostly honest, as it is in a
# real bank, instead of belonging to fraud alone.

#: Share of open accounts that opened on any one day of the period: 1% a month.
NEW_ACCOUNTS_PER_DAY = 0.01 / 30
#: Share of customers living with another customer, at one address in one region.
HOUSEHOLD_CUSTOMER_SHARE = 0.12
HOUSEHOLD_SIZES = {2: 52, 3: 22, 4: 14, 5: 7, 6: 3, 7: 2}
#: Of those households, the share with one phone number between them, and with one device.
#: The two are drawn independently, so some share all three, as a synthetic identity ring does.
HOUSEHOLD_PHONE_RATE = 0.35
HOUSEHOLD_DEVICE_RATE = 0.45
#: Share of devices open to the public (a library, a shop counter), and how many customers of
#: the region sign in on one.
PUBLIC_DEVICE_RATE = 0.003
PUBLIC_DEVICE_USERS = (4, 12)


def schema(config: FraudConfig) -> GraphSchema:
    """Node types of the fraud graph. Edges are built by the pack, not by the
    generic topology models, so the schema declares none."""
    region = LatentFactor(
        name=REGION,
        groups=config.regions,
        params={
            "log_income": GaussianSampler(mean=10.8, sd=0.3),
            "log_balance": GaussianSampler(mean=8.0, sd=0.4),
        },
    )
    customer = NodeType(
        name="Customer",
        count=config.num_customers,
        id_prefix="cust",
        attributes={
            "name": FakerSampler(provider="name"),
            "date_of_birth": FakerSampler(
                provider="date_of_birth", kwargs={"minimum_age": 18, "maximum_age": 85}
            ),
            "email": FakerSampler(provider="email"),
            "phone": FakerSampler(provider="phone_number"),
            "street": FakerSampler(provider="street_address"),
            "city": FakerSampler(provider="city"),
            "segment": CategorySampler(values=["retail", "affluent", "business"], weights=[80, 15, 5]),
            "kyc_tier": CategorySampler(values=[1, 2, 3], weights=[20, 60, 20]),
            "log_income": GaussianSampler(mean="@region.log_income", sd=0.45, decimals=3),
            # Relative propensity to transact; heavy-tailed like real activity.
            "activity": LognormalSampler(mu=0.0, sigma=0.7, decimals=4),
        },
    )
    account = NodeType(
        name="Account",
        count=config.num_accounts,
        id_prefix="acc",
        attributes={
            "customer": ForeignKeySampler(node_type="Customer", same_group=REGION),
            "account_type": CategorySampler(values=ACCOUNT_TYPES, weights=ACCOUNT_TYPE_WEIGHTS),
            "status": CategorySampler(values=["active", "dormant", "closed"], weights=[90, 8, 2]),
            "currency": ConstantSampler(value=config.currency),
            "balance": LognormalSampler(mu="@region.log_balance", sigma=1.2, decimals=2),
        },
    )
    merchant = NodeType(
        name="Merchant",
        count=config.num_merchants,
        id_prefix="mer",
        attributes={
            "name": FakerSampler(provider="company"),
            "category": CategorySampler(values=list(MERCHANT_CATEGORIES), weights=MERCHANT_WEIGHTS),
            "city": FakerSampler(provider="city"),
            # Popularity: a handful of merchants take most of the traffic.
            "prominence": LognormalSampler(mu=0.0, sigma=1.2, decimals=4),
        },
    )
    device = NodeType(
        name="Device",
        count=config.num_devices,
        id_prefix="dev",
        attributes={
            "fingerprint": FakerSampler(provider="uuid4"),
            "device_type": CategorySampler(values=["mobile", "desktop", "tablet"], weights=[65, 25, 10]),
            "os": CategorySampler(values=["android", "ios", "windows", "macos", "linux"], weights=[40, 30, 18, 10, 2]),
        },
    )
    counterparty = NodeType(
        name="Counterparty",
        count=config.num_counterparties,
        id_prefix="cp",
        attributes={
            "name": FakerSampler(provider="company"),
            "country": FakerSampler(provider="country_code"),
            "iban": FakerSampler(provider="iban"),
        },
    )
    return GraphSchema(
        name="fraud",
        latent=[region],
        nodes=[customer, account, merchant, device, counterparty],
        topology=UniformTopology(),
    )


def build_nodes(config: FraudConfig, streams: Streams, shard_size: int, workers: int = 1) -> tuple[dict[str, pl.DataFrame], dict]:
    """Sample every node table and return them with the latent group params."""
    node_schema = schema(config)
    latent = sample_latent(node_schema, streams)
    children = dict(zip((n.name for n in node_schema.nodes), streams.spawn(len(node_schema.nodes))))
    tables: dict[str, pl.DataFrame] = {}
    with node_pool(workers) as executor:
        for node in node_schema.generation_order():
            tables[node.name] = sample_nodes(
                node, node_schema, latent, tables, children[node.name], shard_size, workers=workers, executor=executor
            )
    ordered = {node.name: tables[node.name] for node in node_schema.nodes}
    return ordered, latent


def add_account_dates(accounts: pl.DataFrame, config: FraudConfig, rng: np.random.Generator) -> pl.DataFrame:
    """``opened_at`` strictly before the period so every transaction an
    account makes post-dates its opening. Ages are exponential: most
    accounts are a few years old, a few are very old."""
    age_days = rng.exponential(scale=900.0, size=accounts.height).astype(np.int64) + 1
    opened = [config.period_start - dt.timedelta(days=int(d)) for d in age_days]
    return accounts.with_columns(pl.Series("opened_at", opened, dtype=pl.Date))


def owns_edges(accounts: pl.DataFrame) -> pl.DataFrame:
    return accounts.select(
        pl.col("customer").alias("source"),
        pl.col(ID).alias("target"),
        pl.col("opened_at").alias("since"),
    )


def uses_edges(
    customers: pl.DataFrame,
    devices: pl.DataFrame,
    config: FraudConfig,
    rng: np.random.Generator,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Customer -USES-> Device.

    Every customer gets a primary device; the surplus devices go to random
    customers as second devices; then a share of devices is also used by
    another customer of the same region (a household). Returns the edges and
    the device table with ``first_seen`` filled.
    """
    n_cust, n_dev = customers.height, devices.height
    cust_ids = customers[ID].to_numpy()
    dev_ids = devices[ID].to_numpy()
    cust_region = customers[REGION].to_numpy()

    src = [np.arange(min(n_cust, n_dev))]
    dst = [np.arange(min(n_cust, n_dev))]
    if n_dev > n_cust:
        extra = n_dev - n_cust
        src.append(rng.integers(0, n_cust, size=extra))
        dst.append(np.arange(n_cust, n_dev))
    src_idx = np.concatenate(src)
    dst_idx = np.concatenate(dst)

    # Household sharing: pick devices, then a second customer from the same
    # region as the primary user.
    by_region: dict[int, np.ndarray] = {
        int(r): np.flatnonzero(cust_region == r) for r in np.unique(cust_region)
    }
    n_shared = int(n_dev * HOUSEHOLD_SHARE_RATE)
    shared_dev = rng.choice(n_dev, size=n_shared, replace=False) if n_shared else np.array([], dtype=int)
    primary_of = {int(d): int(s) for s, d in zip(src_idx, dst_idx)}
    extra_src, extra_dst = [], []
    for d in shared_dev:
        owner = primary_of[int(d)]
        pool = by_region[int(cust_region[owner])]
        if len(pool) < 2:
            continue
        other = int(rng.choice(pool))
        if other == owner:
            continue
        extra_src.append(other)
        extra_dst.append(int(d))
    src_idx = np.concatenate([src_idx, np.array(extra_src, dtype=int)])
    dst_idx = np.concatenate([dst_idx, np.array(extra_dst, dtype=int)])

    days_before = rng.exponential(scale=400.0, size=len(src_idx)).astype(np.int64) + 1
    first_seen = [config.period_start - dt.timedelta(days=int(d)) for d in days_before]
    edges = pl.DataFrame(
        {
            "source": cust_ids[src_idx],
            "target": dev_ids[dst_idx],
            "first_seen": pl.Series(first_seen, dtype=pl.Date),
        }
    )
    device_first = edges.group_by("target").agg(pl.col("first_seen").min()).rename({"target": ID})
    devices = devices.join(device_first, on=ID, how="left")
    return edges, devices


def add_households(
    customers: pl.DataFrame, uses: pl.DataFrame, devices: pl.DataFrame, rng: np.random.Generator
) -> tuple[pl.DataFrame, list[tuple[int, int]]]:
    """Customers who live together: one address, sometimes one phone, sometimes one device.

    Returns the customer table and the (customer, device) links to add. Who is chosen does not
    depend on the patterns.
    """
    region = customers[REGION].to_numpy()
    order = rng.permutation(customers.height)[: int(customers.height * HOUSEHOLD_CUSTOMER_SHARE)]
    order = order[np.argsort(region[order], kind="stable")]
    sizes = rng.choice(
        list(HOUSEHOLD_SIZES), size=len(order), p=np.array(list(HOUSEHOLD_SIZES.values())) / sum(HOUSEHOLD_SIZES.values())
    )
    columns = {c: customers[c].to_list() for c in ("phone", "street", "city")}
    device_index = dict(zip(devices[ID].to_list(), range(devices.height)))
    first_device = dict(uses.group_by("source", maintain_order=True).agg(pl.col("target").first()).iter_rows())
    ids = customers[ID]
    links: list[tuple[int, int]] = []
    at = household = 0
    while at < len(order):
        members = order[at : at + int(sizes[household])]
        members = members[region[members] == region[members[0]]].tolist()  # a region's leftovers are a smaller home
        at += len(members)
        household += 1
        shares_phone, shares_device = rng.random(2) < (HOUSEHOLD_PHONE_RATE, HOUSEHOLD_DEVICE_RATE)
        head, others = members[0], members[1:]
        device = first_device.get(ids[head])
        for m in others:
            for c in ("phone", "street", "city") if shares_phone else ("street", "city"):
                columns[c][m] = columns[c][head]
            if shares_device and device is not None:
                links.append((m, device_index[device]))
    return customers.with_columns([pl.Series(c, v) for c, v in columns.items()]), links


def public_device_links(customers: pl.DataFrame, devices: pl.DataFrame, rng: np.random.Generator) -> list[tuple[int, int]]:
    """(customer, device) links for devices many unrelated customers of a region sign in on."""
    region = customers[REGION].to_numpy()
    pools = [np.flatnonzero(region == r) for r in np.unique(region)]
    lo, hi = PUBLIC_DEVICE_USERS
    chosen = rng.choice(devices.height, size=min(devices.height, max(3, round(devices.height * PUBLIC_DEVICE_RATE))), replace=False)
    links: list[tuple[int, int]] = []
    for device in chosen.tolist():
        pool = pools[int(rng.integers(len(pools)))]
        users = rng.choice(pool, size=min(len(pool), int(rng.integers(lo, hi + 1))), replace=False)
        links.extend((int(u), device) for u in users)
    return links
