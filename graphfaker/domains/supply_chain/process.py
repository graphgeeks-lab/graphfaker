"""The legitimate event process: orders, shipments, invoices, deliveries.

Everything an injected pattern has to hide in is made here, and the whole
design follows from one observation: in procurement data almost nothing is
suspicious on its own. An invoice is a number, a late shipment is weather, a
small order is a small order. What makes fraud findable is how those events
sit against the ordinary rhythm of the network, so the ordinary rhythm has to
be real.

What that means in practice:

* **Replenishment is scheduled.** A contract reorders weekly, fortnightly or
  monthly, and keeps to it. Regular intervals are most of the volume, which
  is why an order that arrives off-schedule means something.
* **Ad hoc demand is seasonal.** Quarter ends spike, because budgets do, and
  weekends are quiet. A pattern that ignores the calendar stands out, and one
  that follows it does not.
* **Lead times have a tail.** A lane's delivery time is lognormal around what
  the contract promised, stretched by the region's exposure to delay. Late is
  relative to a promise, not to a constant.
* **Amounts follow the product and the lane.** Quantity times unit cost times
  the region's cost index, with noise, so the amount on an invoice is a
  statement about what was bought rather than a free number.

Events are drawn as numbers, :data:`EVENT` records, a block of orders at a time
so the arrays in flight stay the same size whatever the scale. Nothing is
written out as text here: the assembly does that last, a few days at a time.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterator

import numpy as np
import polars as pl

from graphfaker.backends.tables import ID, SOURCE, TARGET
from graphfaker.domains.supply_chain.config import SupplyChainConfig
from graphfaker.engine.events import cumulative_weights, weighted_positions
from graphfaker.engine.process import blocks, channel_counts
from graphfaker.engine.process import day_weights as engine_day_weights
from graphfaker.engine.process import timestamps as engine_timestamps
from graphfaker.schema.process import (
    ChannelSpec,
    HourWindow,
    ProcessSpec,
    QuarterEndBoost,
    Rounding,
    TimingModel,
)

ORDERS = "ORDERS"
SHIPS = "SHIPS"
INVOICES = "INVOICES"
INTERCOMPANY = "INTERCOMPANY"
DELIVERS = "DELIVERS"

CHANNELS = (ORDERS, SHIPS, INVOICES, INTERCOMPANY, DELIVERS)

#: Columns every event channel carries, in this order.
EVENT_COLUMNS = (SOURCE, TARGET, "event_id", "timestamp", "amount", "quantity", "reference", "scheduled")

#: The node table each channel's source and target are rows of.
ENDS = {
    ORDERS: ("Plant", "Supplier"),
    SHIPS: ("Supplier", "Plant"),
    INVOICES: ("Supplier", "Plant"),
    INTERCOMPANY: ("Supplier", "Supplier"),
    DELIVERS: ("Warehouse", "Customer"),
}

#: One event as numbers. ``source`` and ``target`` are rows of the tables in :data:`ENDS`,
#: ``stamp`` is microseconds since 1970 and ``product`` is what an order is for. ``made`` is the
#: number of the order an order, shipment or invoice belongs to, which is how one refers to
#: another. A planted event has ``-1 - k`` there instead, ``k`` counting planted events.
EVENT = np.dtype(
    [
        ("stamp", "<i8"), ("amount", "<f8"), ("quantity", "<i4"), ("source", "<i4"), ("target", "<i4"),
        ("product", "<i4"), ("made", "<i4"), ("scheduled", "?"),
    ]
)

#: Share of the event budget that is purchase orders. Each order produces a
#: shipment (sometimes two, when a delivery is partial) and an invoice, so
#: this number times about three is the procurement half of the budget.
ORDER_SHARE = 0.28
#: Outbound deliveries to customers, the other half of the network.
DELIVERY_SHARE = 0.12
#: Movements between suppliers that subcontract to each other. Routine in
#: any group, and the reason neither a consignment loop nor a circle of
#: invoices between related parties is suspicious on its own: ordinary
#: suppliers have trading partners too.
INTERCOMPANY_SHARE = 0.06

#: Reorder intervals in days, and how common each one is.
SCHEDULES = np.array([7, 14, 30])
SCHEDULE_WEIGHTS = np.array([0.34, 0.28, 0.38])

#: Share of orders that come from a schedule rather than ad hoc demand.
SCHEDULED_SHARE = 0.62

#: Probability a shipment arrives in two parts instead of one.
PARTIAL_DELIVERY_RATE = 0.12

#: Share of orders placed at a negotiated round figure rather than at
#: quantity times unit cost. Procurement does this constantly: a lot price, a
#: budget line, a quote rounded to the nearest five hundred. It also means a
#: round number is not evidence of anything, which is the point: an invented
#: invoice is round because somebody typed it, and so are thousands of real
#: ones.
ROUND_PRICING_RATE = 0.22
ROUND_PRICING_STEP = 500.0

#: Share of invoices raised with no shipment behind them, for the ordinary
#: reasons: tooling, services, freight charges, goods invoiced on acceptance
#: and delivered after the period. Without this, an invoice with no goods
#: behind it would be proof of fraud rather than the weak signal it is in a
#: real ledger, and the phantom supplier play would be a tutorial.
SERVICE_INVOICE_RATE = 0.07
#: Share of shipments nobody has billed yet when the period ends.
UNBILLED_SHIPMENT_RATE = 0.05

#: Share of inter-company movements that run back up the chain: returns,
#: rework, stock rebalancing. Both directions are ordinary between related
#: companies, which is what stops a reversed movement being a signal.
REVERSE_MOVEMENT_RATE = 0.38

#: Working-day profile. Procurement happens on weekdays, and the last days of
#: a quarter are when the budget gets spent.
WEEKDAY_WEIGHTS = np.array([1.15, 1.2, 1.15, 1.1, 0.95, 0.25, 0.15])
QUARTER_END_BOOST = 2.4
QUARTER_END_DAYS = 6

#: The same three numbers as a declaration the engine can run. Orders land
#: on weekdays, cluster at quarter end, and are placed in office hours, so a
#: 3am order is a thing a detector could notice.
TIMING = TimingModel(
    weekday=tuple(WEEKDAY_WEIGHTS),
    hour=HourWindow(start_hour=8, hours=10),
    quarter_end=QuarterEndBoost(factor=QUARTER_END_BOOST, days=QUARTER_END_DAYS),
)

#: Orders per block. The arrays in flight are a few hundred megabytes at any
#: scale, the same approach the fraud pack uses.
BLOCK_EVENTS = 2_000_000

#: The whole legitimate process as one declaration. Three channels take a
#: share of the event budget and two are produced alongside the orders, one
#: event for one, which is why the shares add up to less than half: an order
#: is three rows by the time it has shipped and been invoiced.
PROCESS = ProcessSpec(
    name="supply_chain",
    channels=(
        ChannelSpec(
            name=ORDERS,
            relationship=ORDERS,
            timing=TIMING,
            share=ORDER_SHARE,
            rounding=Rounding(step=ROUND_PRICING_STEP, rate=ROUND_PRICING_RATE),
        ),
        ChannelSpec(name=SHIPS, relationship=SHIPS, timing=TIMING, derives_from=ORDERS),
        ChannelSpec(name=INVOICES, relationship=INVOICES, timing=TIMING, derives_from=ORDERS),
        ChannelSpec(name=DELIVERS, relationship=DELIVERS, timing=TIMING, share=DELIVERY_SHARE),
        ChannelSpec(name=INTERCOMPANY, relationship=INTERCOMPANY, timing=TIMING, share=INTERCOMPANY_SHARE),
    ),
    block_events=BLOCK_EVENTS,
)


class Population:
    """The network as integer arrays, which is how the process reads it.

    Ids are kept as the node tables' own Series and only materialised when a
    frame is built, so a run at full scale never holds a Python string per
    entity.
    """

    def __init__(self, tables: dict[str, pl.DataFrame], config: SupplyChainConfig):
        self.config = config
        self.ids = {name: frame[ID] for name, frame in tables.items()}
        self.n_suppliers = tables["Supplier"].height
        self.n_plants = tables["Plant"].height
        self.n_products = tables["Product"].height
        self.period_start = np.datetime64(config.period_start, "s")
        self.period_days = config.period_days
        self.period_end = self.period_start + np.timedelta64(config.period_days * 86_400, "s")

        self.supplier_tier = tables["Supplier"]["tier"].to_numpy()
        self.supplier_on_time = tables["Supplier"]["on_time_rate"].to_numpy().astype(np.float64)
        self.supplier_quality = tables["Supplier"]["quality_score"].to_numpy().astype(np.float64)
        self.supplier_region = tables["Supplier"]["region"].to_numpy()
        self.product_cost = tables["Product"]["unit_cost"].to_numpy().astype(np.float64)
        self.customer_spend = tables["Customer"]["annual_spend"].to_numpy().astype(np.float64)
        self.onboarded = (
            tables["Supplier"]["onboarded_at"].to_numpy().astype("datetime64[s]")
            if "onboarded_at" in tables["Supplier"].columns
            else np.full(self.n_suppliers, self.period_start - np.timedelta64(365 * 86_400, "s"))
        )

        # Region parameters, as each supplier has them.
        delay = _region_param(tables, "delay_bias")
        cost = _region_param(tables, "cost_index", default=1.0)
        regions = self.supplier_region.tolist()
        self.supplier_delay = np.array([delay.get(region, 0.0) for region in regions], dtype=np.float64)
        self.supplier_cost = np.array([cost.get(region, 1.0) for region in regions], dtype=np.float64)

    def index(self, label: str, ids: pl.Series) -> np.ndarray:
        """Positions of ``ids`` in ``label``'s table."""
        known = self.ids[label]
        rows = pl.DataFrame({"id": known, "at": np.arange(len(known))})
        return pl.DataFrame({"id": ids}).join(rows, on="id", how="left", maintain_order="left")["at"].to_numpy()


def _region_param(tables: dict[str, pl.DataFrame], param: str, default: float = 0.0) -> dict[int, float]:
    """Latent region parameters are written onto the nodes, not kept apart,
    so read them back off whichever table has them."""
    frame = tables.get("Supplier")
    if frame is None or param not in frame.columns:
        return {}
    pairs = frame.select(["region", param]).unique(subset=["region"])
    return dict(zip(pairs["region"].to_list(), pairs[param].to_list(), strict=False)) if pairs.height else {default: default}


class Contracts:
    """The supply relationships events happen on, as arrays.

    One row per ``SUPPLIES`` edge: who sells to whom, what the contract
    promises, which product the orders are for, and how often the plant
    reorders. Every order in the run points at one of these, which is what
    makes an order from a supplier nobody has a contract with visible.
    """

    def __init__(
        self,
        pop: Population,
        supplies: pl.DataFrame,
        produces: pl.DataFrame,
        rng: np.random.Generator,
    ):
        self.supplier = pop.index("Supplier", supplies[SOURCE])
        self.plant = pop.index("Plant", supplies[TARGET])
        self.lead_days = supplies["contracted_lead_days"].to_numpy().astype(np.float64)
        self.price_index = supplies["unit_price_index"].to_numpy().astype(np.float64)
        self.size = len(self.supplier)

        # Which product a contract is for: one of the ones the plant makes,
        # so an order is for something the plant could actually use.
        by_plant: dict[int, list[int]] = {}
        if produces.height:
            plants = pop.index("Plant", produces[SOURCE])
            products = pop.index("Product", produces[TARGET])
            for plant, product in zip(plants.tolist(), products.tolist(), strict=False):
                by_plant.setdefault(plant, []).append(product)
        fallback = np.arange(pop.n_products)
        self.product = np.array(
            [
                rng.choice(by_plant.get(int(plant), fallback)) if pop.n_products else 0
                for plant in self.plant
            ],
            dtype=np.int64,
        )
        self.schedule = rng.choice(SCHEDULES, size=self.size, p=SCHEDULE_WEIGHTS)
        # Order size in units, per contract rather than per order: a plant
        # that orders a thousand fasteners orders a thousand every time.
        self.quantity = np.maximum(1, np.rint(rng.lognormal(5.0, 0.9, size=self.size))).astype(np.int64)


def day_weights(pop: Population) -> np.ndarray:
    """Relative order volume for each day of the period, from :data:`TIMING`."""
    return engine_day_weights(TIMING, pop.period_start, pop.period_days)


def _stamps(rng: np.random.Generator, pop: Population, weights: np.ndarray, size: int) -> np.ndarray:
    """``size`` timestamps inside the period, following the day profile."""
    return engine_timestamps(rng, TIMING, pop.period_start, weights, size)


def as_events(
    stamps: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    amount: np.ndarray,
    quantity: np.ndarray,
    *,
    product: np.ndarray | int = 0,
    made: np.ndarray | int = 0,
    scheduled: np.ndarray | bool = False,
) -> np.ndarray:
    events = np.empty(len(stamps), dtype=EVENT)
    events["stamp"] = stamps.astype("datetime64[us]").view(np.int64)
    events["amount"] = np.round(amount, 2)
    events["quantity"] = quantity
    events["source"] = source
    events["target"] = target
    events["product"] = product
    events["made"] = made
    events["scheduled"] = scheduled
    return events


def event_counts(budget: int) -> dict[str, int]:
    """How the declaration divides the budget. Orders get at least one even at a
    scale where the share truncates to nothing, so a tiny run still has a
    procurement half."""
    return channel_counts(PROCESS, budget, at_least_one=(ORDERS,))


def expected_events(
    pop: Population, contracts: Contracts, structure: dict[str, pl.DataFrame], budget: int
) -> np.ndarray:
    """About how many ordinary events each supplier is in over the period."""
    counts = event_counts(budget)
    out = np.zeros(pop.n_suppliers)
    if contracts.size:
        often = 1.0 / contracts.schedule
        share = SCHEDULED_SHARE * often / often.sum() + (1.0 - SCHEDULED_SHARE) / contracts.size
        # An order, its shipment and its invoice.
        out += 3 * counts[ORDERS] * np.bincount(contracts.supplier, share, pop.n_suppliers)
    subcontracts = structure.get("SUBCONTRACTS")
    if subcontracts is not None and subcontracts.height:
        for end in (SOURCE, TARGET):
            degree = np.bincount(pop.index("Supplier", subcontracts[end]), minlength=pop.n_suppliers)
            out += counts[INTERCOMPANY] * degree / subcontracts.height
    return out


def legitimate_events(
    rng: np.random.Generator,
    pop: Population,
    contracts: Contracts,
    structure: dict[str, pl.DataFrame],
    budget: int,
    emit: Callable[[str, np.ndarray], None],
) -> None:
    """Every legitimate event within ``budget``, handed to ``emit(channel, events)`` as drawn.

    ``emit`` is where the patterns strip the ordinary activity of the entities
    they recruit. It may draw from ``rng``, so the order of the calls is part
    of what a seed reproduces.
    """
    weights = day_weights(pop)
    counts = event_counts(budget)
    if contracts.size:
        cycle_weight = 1.0 / contracts.schedule.astype(np.float64)
        by_cycle = cumulative_weights(cycle_weight / cycle_weight.sum())
        for start, stop in blocks(counts[ORDERS], PROCESS.block_events):
            for channel, events in _order_block(rng, pop, contracts, weights, by_cycle, start, stop):
                emit(channel, events)

    for channel, made in ((DELIVERS, _deliveries), (INTERCOMPANY, _movements)):
        for events in made(rng, pop, structure, weights, counts[channel]):
            emit(channel, events)


def _order_block(
    rng: np.random.Generator,
    pop: Population,
    contracts: Contracts,
    weights: np.ndarray,
    by_cycle: np.ndarray,
    first: int,
    last: int,
) -> list[tuple[str, np.ndarray]]:
    """Orders ``first`` to ``last``, and the shipments and invoices they cause.

    The three are produced together because they are one story: an order is
    placed, goods arrive against it late or on time, and an invoice follows
    the goods. Keeping them together is what makes an invoice with no
    shipment behind it a thing that can be looked for.
    """
    size = last - first
    # Which contract each order belongs to. Scheduled orders are spread over
    # the contracts that have a short cycle, ad hoc ones over all of them.
    scheduled_count = int(size * SCHEDULED_SHARE)
    contract = np.concatenate(
        [
            weighted_positions(rng, by_cycle, scheduled_count),
            rng.integers(0, contracts.size, size=size - scheduled_count),
        ]
    )
    scheduled = np.arange(size) < scheduled_count

    # Scheduled orders land on the contract's cycle; ad hoc ones follow the
    # calendar's own rhythm.
    offsets = rng.integers(0, max(1, pop.period_days), size=size)
    cycle = contracts.schedule[contract]
    on_cycle = (offsets // cycle) * cycle + rng.integers(0, 2, size=size)
    day = np.where(scheduled, np.clip(on_cycle, 0, pop.period_days - 1), rng.choice(len(weights), size=size, p=weights))
    seconds = 8 * 3600 + rng.integers(0, 10 * 3600, size=size)
    order_ts = pop.period_start + (day * 86_400 + seconds).astype("timedelta64[s]")
    del offsets, cycle, on_cycle, day, seconds

    supplier = contracts.supplier[contract]
    plant = contracts.plant[contract]
    product = contracts.product[contract]
    quantity = np.maximum(
        1, np.rint(contracts.quantity[contract] * rng.lognormal(0.0, 0.35, size=size))
    ).astype(np.int64)
    unit_cost = pop.product_cost[product] if pop.n_products else np.ones(size)
    amount = quantity * unit_cost * contracts.price_index[contract] * pop.supplier_cost[supplier]
    rounded = rng.random(size) < ROUND_PRICING_RATE
    amount = np.where(
        rounded,
        np.maximum(ROUND_PRICING_STEP, np.rint(amount / ROUND_PRICING_STEP) * ROUND_PRICING_STEP),
        amount,
    )

    # Shipments: the contract promises a lead time and the lane delivers
    # around it, worse where the region is exposed. A late shipment is late
    # against its own promise.
    punctuality = pop.supplier_on_time[supplier]
    lead = contracts.lead_days[contract] * rng.lognormal(
        mean=0.05 + pop.supplier_delay[supplier] * 0.2 + (1.0 - punctuality) * 0.6, sigma=0.35, size=size
    )
    lead = np.clip(lead, 1.0, 365.0)
    ship_ts = order_ts + (lead * 86_400).astype(np.int64).astype("timedelta64[s]")
    del unit_cost, punctuality, lead, contract

    # Some deliveries arrive in two parts, which is ordinary and is also what
    # a split pattern looks like if you only count rows.
    partial = rng.random(size) < PARTIAL_DELIVERY_RATE
    ship_quantity = np.where(partial, np.maximum(1, quantity // 2), quantity)

    # Invoices follow the goods, a few days behind.
    invoice_ts = ship_ts + (rng.integers(1, 6, size=size) * 86_400).astype("timedelta64[s]")
    # An invoice bills what was agreed, so a negotiated round figure stays
    # round all the way through. Anything else would make roundness on an
    # invoice mean fraud by construction.
    invoice_amount = np.where(rounded, amount, amount * rng.normal(1.0, 0.01, size=size).clip(0.95, 1.05))

    # Not every order produces both a shipment and an invoice inside the
    # window, which is what keeps "invoice with no shipment" a weak signal.
    billed = rng.random(size) >= UNBILLED_SHIPMENT_RATE
    shipped = rng.random(size) >= SERVICE_INVOICE_RATE
    made = np.arange(first, last)

    def kept(which: np.ndarray, stamps: np.ndarray, money: np.ndarray, units: np.ndarray) -> np.ndarray:
        at = np.flatnonzero((stamps <= pop.period_end) & which)
        return as_events(
            stamps[at], supplier[at], plant[at], money[at], units[at], made=made[at], scheduled=scheduled[at]
        )

    return [
        (ORDERS, as_events(order_ts, plant, supplier, amount, quantity, product=product, made=made, scheduled=scheduled)),
        (SHIPS, kept(shipped, ship_ts, amount * (ship_quantity / np.maximum(quantity, 1)), ship_quantity)),
        (INVOICES, kept(billed, invoice_ts, invoice_amount, quantity)),
    ]


def _column(draw: Callable[[int], np.ndarray], size: int, dtype: str) -> np.ndarray:
    """``draw(size)`` kept as ``dtype``, drawn a block at a time.

    A generator gives the same numbers however many calls they are asked for
    in, so this only saves the memory of the wide ones.
    """
    out = np.empty(size, dtype=dtype)
    for first, last in blocks(size, PROCESS.block_events):
        out[first:last] = draw(last - first)
    return out


def _deliveries(
    rng: np.random.Generator,
    pop: Population,
    structure: dict[str, pl.DataFrame],
    weights: np.ndarray,
    size: int,
) -> Iterator[np.ndarray]:
    """Outbound deliveries, warehouse to customer, in proportion to spend."""
    serves = structure.get("SERVES")
    if serves is None or serves.height == 0 or size <= 0:
        return
    spend = pop.customer_spend
    if spend.sum() and len(spend) == serves.height:
        by_spend = cumulative_weights(spend / spend.sum())
        chosen = _column(lambda n: weighted_positions(rng, by_spend, n), size, "i4")
    else:
        chosen = _column(lambda n: rng.integers(0, serves.height, size=n), size, "i4")
    stamps = _stamps(rng, pop, weights, size)
    units = _column(lambda n: np.maximum(1, np.rint(rng.lognormal(2.4, 0.9, size=n))), size, "i4")
    price = _column(lambda n: rng.lognormal(3.0, 0.6, size=n), size, "f8")
    source, target = pop.index("Warehouse", serves[SOURCE]), pop.index("Customer", serves[TARGET])
    for first, last in blocks(size, PROCESS.block_events):
        part = slice(first, last)
        yield as_events(stamps[part], source[chosen[part]], target[chosen[part]], units[part] * price[part], units[part])


def _movements(
    rng: np.random.Generator,
    pop: Population,
    structure: dict[str, pl.DataFrame],
    weights: np.ndarray,
    size: int,
) -> Iterator[np.ndarray]:
    """Movements between suppliers that subcontract to each other.

    Rare, legitimate, and the reason a loop of goods between related parties
    is not automatically a kiting ring.
    """
    subcontracts = structure.get("SUBCONTRACTS")
    if subcontracts is None or subcontracts.height == 0 or size <= 0:
        return
    chosen = _column(lambda n: rng.integers(0, subcontracts.height, size=n), size, "i4")
    stamps = _stamps(rng, pop, weights, size)
    quantity = _column(lambda n: np.maximum(1, np.rint(rng.lognormal(3.6, 1.0, size=n))), size, "i4")
    price = _column(lambda n: rng.lognormal(3.2, 0.7, size=n), size, "f8")
    # Goods go down the chain and returns, rework and rebalancing come back
    # up it, so a pair of related companies ships both ways. Without this,
    # any movement against the subcontracting direction would be proof of
    # something, and a circle of goods would be found by looking for one
    # reversed edge rather than by finding the circle.
    upstream = _column(lambda n: rng.random(n) < REVERSE_MOVEMENT_RATE, size, "?")
    buyer, seller = pop.index("Supplier", subcontracts[SOURCE]), pop.index("Supplier", subcontracts[TARGET])
    for first, last in blocks(size, PROCESS.block_events):
        part = slice(first, last)
        up, pair = upstream[part], chosen[part]
        yield as_events(
            stamps[part],
            np.where(up, seller[pair], buyer[pair]),
            np.where(up, buyer[pair], seller[pair]),
            quantity[part] * price[part],
            quantity[part],
        )


def to_date(value: np.datetime64) -> dt.date:
    return value.astype("datetime64[D]").astype(dt.date)
