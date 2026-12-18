"""The legitimate transaction process.

Everything here is vectorised with numpy so 90M transactions is a matter of
memory, not of Python loops. Realism comes from four things a uniform random
transaction model (gen-fraud-graph's, for one) leaves out:

* **Recurring flows.** Salary from employers on payday, rent on the first of
  the month, utilities and subscriptions on their own schedule. Most of a
  real account's volume is boring and periodic, and it is the background
  laundering patterns have to hide in.
* **Repeat partners.** An account transfers mostly to a small set of
  contacts drawn with same-region preference and activity weighting; only a
  quarter of transfers go to strangers. This gives the P2P layer hubs,
  clustering and community structure instead of an Erdős–Rényi soup.
* **Merchant popularity.** Card payments go to merchants in proportion to a
  heavy-tailed prominence, mostly within the customer's region.
* **Seasonality and income scaling.** Hour-of-day and day-of-week profiles per
  channel; amounts scale with the customer's income.

Balances are not tracked as a running ledger; amounts are income-aware but an
account is not prevented from overspending. That is a deliberate Phase 1
simplification and is noted in the design document.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from graphfaker.backends.tables import ID
from graphfaker.domains.fraud.config import FraudConfig
from graphfaker.domains.fraud.entities import (
    MERCHANT_CATEGORIES,
    REGION,
    STATUS_ACTIVITY,
)
from graphfaker.domains.fraud.rates import ASSUMED, Rates
from graphfaker.engine.events import EVENT, cumulative_weights, weighted_positions
from graphfaker.engine.process import (
    actor_counts,
    actor_mix_matrix,
    hours_of_day,
    schedule_days,
    split_by_mix,
)
from graphfaker.engine.process import amounts as engine_amounts
from graphfaker.engine.process import day_weights as engine_day_weights
from graphfaker.engine.process import monthly_dates as engine_monthly_dates
from graphfaker.engine.process import timestamps as engine_timestamps
from graphfaker.schema.process import (
    ActorMix,
    ChannelSpec,
    HourProfile,
    Lognormal,
    Mixture,
    MonthlySchedule,
    ProcessSpec,
    TimingModel,
)

PAYS, TRANSFERS, WIRES = "PAYS", "TRANSFERS", "WIRES"
CHANNELS = (PAYS, TRANSFERS, WIRES)

#: Channel mix by account type: (PAYS, TRANSFERS, WIRES).
CHANNEL_MIX = ASSUMED.channel_mix

#: Day-of-week weights, Monday first.
WEEKDAY_PROFILE = {
    PAYS: [1.0, 1.0, 1.0, 1.05, 1.2, 1.15, 0.9],
    TRANSFERS: [1.1, 1.05, 1.0, 1.0, 1.15, 0.6, 0.5],
    WIRES: [1.2, 1.1, 1.1, 1.1, 1.2, 0.15, 0.1],
}
#: Hour-of-day weights: quiet nights, a lunchtime peak, an evening peak.
HOUR_PROFILE = ASSUMED.hours
BUSINESS_HOURS = np.array([0.0] * 8 + [1.0] * 10 + [0.0] * 6)

#: The three channels' timing, as declarations the engine runs. One per
#: channel because a card payment, a transfer and a wire do not share a
#: week: a wire on a Saturday is nearly unheard of and a card payment is
#: not.
TIMING = {
    channel: TimingModel(weekday=tuple(profile), hour=HourProfile(weights=tuple(HOUR_PROFILE)))
    for channel, profile in WEEKDAY_PROFILE.items()
}

#: Salary and scheduled payments land inside the working day rather than
#: following the card-payment curve.
BUSINESS_HOURS_PROFILE = HourProfile(weights=tuple(BUSINESS_HOURS))

#: Legitimate transfer and wire amount profiles (log-normal), income-neutral.
#: Transfers are a mixture: everyday amounts plus a large-transfer component
#: (rent, tuition, a car) so the tail reaches the thousands the way real
#: P2P rails do. Without it any four-figure transfer is an outlier.
TRANSFER_AMOUNT = (4.6, 1.1)
LARGE_TRANSFER_AMOUNT = (7.8, 0.9)
LARGE_TRANSFER_RATE = 0.08
WIRE_AMOUNT = (7.0, 0.9)


#: Everyday amounts plus a large component, as one declaration.
TRANSFER_MIXTURE = Mixture(
    base=Lognormal(mean=TRANSFER_AMOUNT[0], sigma=TRANSFER_AMOUNT[1]),
    rare=Lognormal(mean=LARGE_TRANSFER_AMOUNT[0], sigma=LARGE_TRANSFER_AMOUNT[1]),
    rare_rate=LARGE_TRANSFER_RATE,
)
WIRE_MODEL = Lognormal(mean=WIRE_AMOUNT[0], sigma=WIRE_AMOUNT[1])


def transfer_amounts(rng: np.random.Generator, n: int) -> np.ndarray:
    """Income-neutral legitimate transfer amounts from the mixture."""
    return engine_amounts(rng, TRANSFER_MIXTURE, n)


#: Sensitivity of amounts to income: amount *= exp(k * (log_income - mean)).
INCOME_ELASTICITY = 0.5

# "deposit" is here so that word is never fraud-only: structuring writes it too, and before
# 1.5 no legitimate transfer did, which made the memo a perfect giveaway. "order" is here for the
# same reason the other way round: only lookalike marketplaces wrote it, so it cleared them.
TRANSFER_MEMOS = ["", "rent share", "dinner", "gift", "invoice", "loan repayment", "tickets", "thanks",
                  "deposit", "order"]
TRANSFER_MEMO_WEIGHTS = [40, 8, 12, 10, 8, 6, 6, 10, 4, 5]
#: Every memo the ordinary process writes; an event holds the position.
MEMOS = [*TRANSFER_MEMOS, "salary", "international transfer"]

#: Share of the P2P layer that goes to a known contact rather than a stranger.
CONTACT_RATE = 0.75
#: Share of card payments made in the customer's own region.
LOCAL_MERCHANT_RATE = 0.8
#: Share of the transaction budget spent on recurring flows. The budget per
#: account is fixed by the scale convention, so participation in scheduled
#: flows is thinned to keep the periodic share realistic at any budget.
RECURRING_SHARE = 0.3
#: Participation rates in scheduled flows at full participation.
RENT_RATE, UTILITY_RATE, SUBSCRIPTION_MEAN = 0.55, 0.7, 1.5

#: Events per block of the ad hoc process. The process is vectorised over a
#: block of accounts at a time, so this bounds the numpy arrays and the
#: polars conversion in flight to a few hundred megabytes whatever the scale.
ADHOC_BLOCK_ROWS = 4_000_000

#: When salary lands. Most employers pay on the 25th, the rest over the last
#: days of the month, and a few on the 1st.
PAYDAY = MonthlySchedule(day_min=1, day_max=28, days=(25, 26, 27, 28, 1), weights=(0.4, 0.15, 0.15, 0.2, 0.1))

#: The whole ordinary process as one declaration.
#:
#: The three ad hoc channels take no share of the budget each. The budget is
#: spread over the accounts in proportion to how active they are, and then
#: each account's events divide by what kind of account it is, which is the
#: :class:`ActorMix` below: a credit card makes no wires, a savings account
#: makes almost no card payments. Flat shares could not say that.
PROCESS = ProcessSpec(
    name="fraud",
    channels=(
        ChannelSpec(name=PAYS, relationship=PAYS, timing=TIMING[PAYS]),
        ChannelSpec(name=TRANSFERS, relationship=TRANSFERS, timing=TIMING[TRANSFERS], amount=TRANSFER_MIXTURE),
        ChannelSpec(name=WIRES, relationship=WIRES, timing=TIMING[WIRES], amount=WIRE_MODEL),
        ChannelSpec(
            name="salary",
            relationship=TRANSFERS,
            timing=TimingModel(hour=BUSINESS_HOURS_PROFILE),
            schedule=PAYDAY,
        ),
        ChannelSpec(
            name="rent",
            relationship=PAYS,
            timing=TimingModel(hour=HourProfile(weights=tuple(HOUR_PROFILE))),
            schedule=MonthlySchedule(day_min=1, day_max=5),
            participation=RENT_RATE,
        ),
        ChannelSpec(
            name="utilities",
            relationship=PAYS,
            timing=TimingModel(hour=HourProfile(weights=tuple(HOUR_PROFILE))),
            schedule=MonthlySchedule(day_min=8, day_max=20),
            participation=UTILITY_RATE,
        ),
        ChannelSpec(
            name="subscription",
            relationship=PAYS,
            timing=TimingModel(hour=HourProfile(weights=tuple(HOUR_PROFILE))),
            schedule=MonthlySchedule(day_min=1, day_max=28),
        ),
    ),
    actor_mix=ActorMix(by="account_type", channels=(PAYS, TRANSFERS, WIRES), shares=CHANNEL_MIX),
    block_events=ADHOC_BLOCK_ROWS,
)


class Categories:
    """A short text column as small integers. ``column.is_("checking", "credit")`` is a mask.

    As fixed-width text, account type and status took 60 bytes an account between them."""

    def __init__(self, column: pl.Series):
        self.names: list[str] = column.unique().sort().to_list()
        place = {name: i for i, name in enumerate(self.names)}
        self.codes = column.replace_strict(place, return_dtype=pl.Int8).to_numpy()

    def __len__(self) -> int:
        return len(self.codes)

    def is_(self, *names: str) -> np.ndarray:
        return np.isin(self.codes, [i for i, name in enumerate(self.names) if name in names])

    def lookup(self, table: Mapping[str, Any]) -> np.ndarray:
        """``table[value]`` for every row."""
        return np.array([table[name] for name in self.names], dtype=float)[self.codes]


@dataclass
class Population:
    """Column arrays the process and the typologies both read.

    The id columns stay polars Series, which share the node tables' memory
    (16 bytes a row); as numpy object arrays they would be a Python string
    per row, about four times that, and at ``scale=1.0`` more than a
    gigabyte for nothing. ``ids[i]`` gives one id, ``ids.gather(index)`` many.
    """

    account_ids: pl.Series
    account_region: np.ndarray
    account_type: Categories
    account_status: Categories
    account_customer: np.ndarray  # index into customers
    account_opened: np.ndarray  # datetime64[D]
    customer_ids: pl.Series
    customer_region: np.ndarray
    customer_segment: Categories
    customer_log_income: np.ndarray
    customer_activity: np.ndarray
    merchant_ids: pl.Series
    merchant_region: np.ndarray
    merchant_category: Categories
    merchant_prominence: np.ndarray
    counterparty_ids: pl.Series
    period_start: np.datetime64  # [s]
    period_days: int
    _sizes: dict[str, int] = field(default_factory=dict)
    #: Per account, the chance a transfer goes to someone it knows, when it differs from
    #: ``CONTACT_RATE`` for some accounts (``count_signal``); otherwise ``None``.
    known_partner_share: np.ndarray | None = None
    #: The rates the bank is drawn with (``FraudConfig.rates``).
    rates: Rates = ASSUMED

    @property
    def n_accounts(self) -> int:
        return self.size("account")

    @functools.cached_property
    def account_log_income(self) -> np.ndarray:
        return self.customer_log_income[self.account_customer]

    @functools.cached_property
    def _mean_log_income(self) -> float:
        return float(self.customer_log_income.mean())

    @functools.cached_property
    def account_weight(self) -> np.ndarray:
        """Relative transaction rate of every account."""
        type_factor = self.account_type.lookup(self.rates.account_activity)
        status_factor = self.account_status.lookup(STATUS_ACTIVITY)
        return self.customer_activity[self.account_customer] * type_factor * status_factor


    @functools.cached_property
    def merchant_spend(self) -> tuple[np.ndarray, np.ndarray]:
        """Each merchant's log-amount mean and spread, from its category."""
        category = self.merchant_category
        return (
            category.lookup({name: MERCHANT_CATEGORIES[name][0] for name in category.names}),
            category.lookup({name: MERCHANT_CATEGORIES[name][1] for name in category.names}),
        )

    def ids(self, table: str, index: np.ndarray) -> pl.Series:
        """The ids at ``index`` of ``account``, ``merchant`` or ``counterparty``
        as a polars column.

        Generated ids are ``prefix_position``, so the column is composed in
        polars from the integer positions (a few bytes a row) instead of
        indexing a numpy array of Python strings (a Python object a row, 90M
        of them at scale 1.0). Ids that do not follow the convention take the
        slow path.
        """
        table_ids: pl.Series = getattr(self, f"{table}_ids")
        prefix = self._prefix(table)
        if prefix is None:
            return table_ids.gather(np.asarray(index, dtype=np.int64))
        return (prefix + pl.Series(np.asarray(index, dtype=np.int64)).cast(pl.String)).alias("id")

    def prefix(self, table: str) -> str:
        """What every id of ``table`` starts with ("" when ids are not numbered)."""
        return self._prefix(table) or ""

    def positions(self, table: str, ids: pl.Series) -> np.ndarray:
        """The row position of each id: what :meth:`ids` undoes."""
        prefix = self._prefix(table)
        if prefix is not None:
            return ids.str.strip_prefix(prefix).cast(pl.Int32).to_numpy()
        table_ids: pl.Series = getattr(self, f"{table}_ids")
        rows = pl.DataFrame({"id": table_ids, "at": np.arange(len(table_ids), dtype=np.int32)})
        return pl.DataFrame({"id": ids}).join(rows, on="id", how="left", maintain_order="left")["at"].to_numpy()

    @functools.cached_property
    def _prefixes(self) -> dict[str, str | None]:
        found: dict[str, str | None] = {}
        for table in ("account", "merchant", "counterparty"):
            table_ids: pl.Series = getattr(self, f"{table}_ids")
            found[table] = None
            if len(table_ids):
                head, _, tail = str(table_ids[0]).rpartition("_")
                expected = (head + "_") + pl.Series(np.arange(len(table_ids))).cast(pl.String)
                if tail == "0" and bool((table_ids == expected).all()):
                    found[table] = head + "_"
        return found

    def _prefix(self, table: str) -> str | None:
        return self._prefixes[table]

    def forget_entities(self) -> None:
        """Let go of what only placing patterns needs: the prefixes are enough to write ids."""
        self.customer_ids = self.customer_ids.clear()
        for table in ("account", "merchant", "counterparty"):
            if self._prefix(table) is not None:
                self._sizes[table] = len(getattr(self, f"{table}_ids"))
                setattr(self, f"{table}_ids", getattr(self, f"{table}_ids").clear())

    def size(self, table: str) -> int:
        return self._sizes.get(table, len(getattr(self, f"{table}_ids")))

    def forget_activity(self) -> None:
        """Let go of what only drawing transactions needs. Ids can still be written out."""
        self.__dict__.pop("account_weight", None)
        self.__dict__.pop("account_log_income", None)

    def income_factor(self, account_idx: np.ndarray) -> np.ndarray:
        """Spending relative to the average earner; cached inputs, because the
        typologies ask for one account at a time."""
        centred = self.account_log_income[account_idx] - self._mean_log_income
        return np.exp(INCOME_ELASTICITY * centred)

    def accounts_in_region(self, region: int, mask: np.ndarray | None = None) -> np.ndarray:
        selected = self.account_region == region
        if mask is not None:
            selected &= mask
        return np.flatnonzero(selected)


def population(tables: dict[str, pl.DataFrame], config: FraudConfig) -> Population:
    customers, accounts = tables["Customer"], tables["Account"]
    merchants, counterparties = tables["Merchant"], tables["Counterparty"]
    # the customer of each account as a row position, by a join rather than a
    # dict of every customer id (a gigabyte of Python objects at scale 1.0)
    positions = customers.select(pl.col(ID).alias("customer"), pl.int_range(pl.len(), dtype=pl.Int64).alias("_i"))
    account_customer = (
        accounts.select("customer").join(positions, on="customer", how="left", maintain_order="left")["_i"].to_numpy()
    )
    return Population(
        account_ids=accounts[ID],
        account_region=accounts[REGION].to_numpy(),
        account_type=Categories(accounts["account_type"]),
        account_status=Categories(accounts["status"]),
        account_customer=account_customer,
        account_opened=accounts["opened_at"].to_numpy().astype("datetime64[D]"),
        customer_ids=customers[ID],
        customer_region=customers[REGION].to_numpy(),
        customer_segment=Categories(customers["segment"]),
        customer_log_income=customers["log_income"].to_numpy().astype(float),
        customer_activity=customers["activity"].to_numpy().astype(float),
        merchant_ids=merchants[ID],
        merchant_region=merchants[REGION].to_numpy(),
        merchant_category=Categories(merchants["category"]),
        merchant_prominence=merchants["prominence"].to_numpy().astype(float),
        counterparty_ids=counterparties[ID],
        period_start=np.datetime64(config.period_start.isoformat(), "s"),
        period_days=config.period_days,
        rates=config.rate_set,
    )


# ----------------------------------------------------------------- timing


def day_weights(pop: Population, channel: str) -> np.ndarray:
    """The channel's relative volume for each day of the period."""
    return engine_day_weights(TIMING[channel], pop.period_start, pop.period_days)


def sample_timestamps(
    rng: np.random.Generator,
    pop: Population,
    n: int,
    channel: str,
    hours: np.ndarray | None = None,
) -> np.ndarray:
    """``n`` timestamps over the period following the channel's seasonality.

    ``hours`` overrides the bank's hour profile, which is how wires land inside the working day.
    """
    timing = TIMING[channel]
    hours = pop.rates.hours if hours is None else hours
    if not np.array_equal(hours, HOUR_PROFILE):
        timing = timing.model_copy(update={"hour": HourProfile(weights=tuple(hours))})
    return engine_timestamps(rng, timing, pop.period_start, day_weights(pop, channel), n)


def monthly_dates(pop: Population, day_of_month: np.ndarray) -> list[np.ndarray]:
    """For every period month, the timestamp of ``day_of_month`` per row (or
    NaT when that day falls outside the period)."""
    return engine_monthly_dates(pop.period_start, pop.period_days, day_of_month)


def _events(source, target, amount, timestamp, memo: int | np.ndarray = 0, recurring: bool = False) -> np.ndarray:
    """One block of a channel as :data:`~graphfaker.engine.events.EVENT` records. ``source`` and
    ``target`` are row positions, ``memo`` a position in :data:`MEMOS` or one per row."""
    out = np.empty(len(source), dtype=EVENT)
    out["source"], out["target"] = source, target
    out["amount"] = np.round(np.asarray(amount, dtype=float), 2)
    out["stamp"] = np.asarray(timestamp).astype("datetime64[us]").astype(np.int64)
    out["memo"], out["recurring"] = memo, recurring
    return out


# --------------------------------------------------------------- merchants


class MerchantIndex:
    """Prominence-weighted merchant lookup by region and category."""

    def __init__(self, pop: Population):
        self.pop = pop
        #: (region, category) -> the merchants and their cumulative weights.
        self._by_key: dict[tuple[int | None, str | None], tuple[np.ndarray, np.ndarray]] = {}

    def _entry(self, region: int | None, category: str | None) -> tuple[np.ndarray, np.ndarray]:
        key = (region, category)
        if key not in self._by_key:
            mask = np.ones(self.pop.size("merchant"), dtype=bool)
            if region is not None:
                mask &= self.pop.merchant_region == region
            if category is not None:
                mask &= self.pop.merchant_category.is_(category)
            idx = np.flatnonzero(mask)
            prominence = self.pop.merchant_prominence[idx]
            weights = prominence / prominence.sum() if len(idx) else prominence
            self._by_key[key] = (idx, cumulative_weights(weights) if len(idx) else weights)
        return self._by_key[key]

    def choose(self, rng: np.random.Generator, n: int, region: int | None, category: str | None) -> np.ndarray:
        idx, weights = self._entry(region, category)
        if len(idx) == 0 and region is not None:
            idx, weights = self._entry(None, category)
        if len(idx) == 0:
            idx, weights = self._entry(None, None)
        return idx[weighted_positions(rng, weights, n)]

    def choose_for_accounts(
        self, rng: np.random.Generator, account_idx: np.ndarray, category: str | None
    ) -> np.ndarray:
        """One merchant per account, local with :data:`LOCAL_MERCHANT_RATE`."""
        out = np.empty(len(account_idx), dtype=np.int64)
        local = rng.random(len(account_idx)) < LOCAL_MERCHANT_RATE
        regions = self.pop.account_region[account_idx]
        for region in np.unique(regions[local]):
            rows = np.flatnonzero(local & (regions == region))
            out[rows] = self.choose(rng, len(rows), int(region), category)
        rows = np.flatnonzero(~local)
        if len(rows):
            out[rows] = self.choose(rng, len(rows), None, category)
        return out


def merchant_amounts(
    rng: np.random.Generator, pop: Population, merchant_idx: np.ndarray, account_idx: np.ndarray
) -> np.ndarray:
    mu, sigma = pop.merchant_spend
    return rng.lognormal(mu[merchant_idx], sigma[merchant_idx]) * pop.income_factor(account_idx)


# --------------------------------------------------------------- contacts


@dataclass
class Contacts:
    """Each account's transfer partners, flat with offsets."""

    offsets: np.ndarray
    counts: np.ndarray
    partners: np.ndarray

    def sample(self, rng: np.random.Generator, source_idx: np.ndarray) -> np.ndarray:
        pick = rng.integers(0, self.counts[source_idx])
        return self.partners[self.offsets[source_idx] + pick]


def build_contacts(rng: np.random.Generator, pop: Population, weights: np.ndarray) -> Contacts:
    """2–6 partners per account: 70% from the same region, weighted by
    activity so hubs emerge, never the account itself."""
    n = pop.n_accounts
    counts = rng.integers(2, 7, size=n)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    partners = np.empty(counts.sum(), dtype=np.int32)
    anyone = cumulative_weights(weights / weights.sum())
    regions = np.unique(pop.account_region)
    region_members = {int(r): np.flatnonzero(pop.account_region == r) for r in regions}

    source_of_slot = np.repeat(np.arange(n), counts)
    local = rng.random(len(source_of_slot)) < 0.7
    slot_region = pop.account_region[source_of_slot]
    for region in regions:
        rows = np.flatnonzero(local & (slot_region == region))
        members = region_members[int(region)]
        if len(members) < 2:
            local[rows] = False
            continue
        nearby = cumulative_weights(weights[members] / weights[members].sum())
        partners[rows] = members[weighted_positions(rng, nearby, len(rows))]
    rows = np.flatnonzero(~local)
    partners[rows] = weighted_positions(rng, anyone, len(rows))

    # Resample the rare self-partner.
    for _ in range(5):
        bad = np.flatnonzero(partners == source_of_slot)
        if not len(bad):
            break
        partners[bad] = weighted_positions(rng, anyone, len(bad))
    return Contacts(offsets=offsets, counts=counts, partners=partners)


# --------------------------------------------------------------- recurring


def recurring_participation(pop: Population, budget: int) -> float:
    """Fraction of eligible accounts that take part in scheduled flows so that
    recurring events stay near :data:`RECURRING_SHARE` of the budget."""
    months = max(1, round(pop.period_days / 30))
    checking = int((pop.account_status.is_("active") & pop.account_type.is_("checking")).sum())
    per_month = checking * (RENT_RATE + UTILITY_RATE * 1.5 + SUBSCRIPTION_MEAN + 1.0)
    expected = per_month * months
    return float(min(1.0, RECURRING_SHARE * budget / expected)) if expected else 1.0


#: Takes a channel and its next block of events, keeps the ones that stand, and says how many.
Emit = Callable[[str, np.ndarray], int]


def recurring_flows(
    rng: np.random.Generator,
    pop: Population,
    merchants: MerchantIndex,
    emit: Emit,
    participation: float = 1.0,
) -> int:
    """Salaries, rent, utilities and subscriptions. Returns how many were kept."""
    kept = 0
    active = pop.account_status.is_("active")
    checking = active & pop.account_type.is_("checking")
    business = active & pop.account_type.is_("business")
    checking_idx = np.flatnonzero(checking)

    # --- salary: employer (business account) -> the customer's first checking
    #     account, monthly on payday.
    _, first = np.unique(pop.account_customer[checking_idx], return_index=True)
    acc_idx = checking_idx[np.sort(first)]
    acc_idx = acc_idx[~pop.customer_segment.is_("business")[pop.account_customer[acc_idx]]]
    acc_idx = acc_idx[rng.random(len(acc_idx)) < participation]
    if len(acc_idx) and business.any():
        cust_idx = pop.account_customer[acc_idx]
        employer = np.empty(len(acc_idx), dtype=np.int64)
        biz_by_region = {
            int(r): np.flatnonzero(business & (pop.account_region == r)) for r in np.unique(pop.account_region)
        }
        biz_all = np.flatnonzero(business)
        for region in np.unique(pop.account_region[acc_idx]):
            rows = np.flatnonzero(pop.account_region[acc_idx] == region)
            pool = biz_by_region.get(int(region))
            pool = pool if pool is not None and len(pool) else biz_all
            employer[rows] = rng.choice(pool, size=len(rows))
        payday = schedule_days(rng, PROCESS.channel("salary").schedule, len(acc_idx))
        monthly = np.exp(pop.customer_log_income[cust_idx]) / 12.0
        for stamps in monthly_dates(pop, payday):
            ok = ~np.isnat(stamps)
            if not ok.any():
                continue
            hour = hours_of_day(rng, PROCESS.channel("salary").timing.hour, int(ok.sum()))
            ts = stamps[ok] + (hour * 3_600).astype("timedelta64[s]")
            amount = monthly[ok] * rng.normal(1.0, 0.01, size=ok.sum())
            kept += emit(TRANSFERS, _events(employer[ok], acc_idx[ok], amount, ts, memo=MEMOS.index("salary"), recurring=True))

    # --- rent, utilities, subscriptions: fixed merchant, fixed day, stable amount.
    def scheduled(category: str, accounts: np.ndarray, per_account: np.ndarray, jitter: float):
        """One recurring flow, on the day and at the hour its channel declares."""
        nonlocal kept
        channel = PROCESS.channel(category)
        acc = np.repeat(accounts, per_account)
        if not len(acc):
            return
        merchant = merchants.choose_for_accounts(rng, acc, category)
        day = schedule_days(rng, channel.schedule, len(acc))
        base = merchant_amounts(rng, pop, merchant, acc)
        for stamps in monthly_dates(pop, day):
            ok = ~np.isnat(stamps)
            if not ok.any():
                continue
            hour = hours_of_day(rng, HourProfile(weights=pop.rates.hour_profile), int(ok.sum()))
            ts = stamps[ok] + (hour * 3_600).astype("timedelta64[s]")
            amount = base[ok] * rng.normal(1.0, jitter, size=ok.sum())
            kept += emit(PAYS, _events(acc[ok], merchant[ok], amount, ts, recurring=True))

    renters = checking_idx[rng.random(len(checking_idx)) < RENT_RATE * participation]
    scheduled("rent", renters, np.ones(len(renters), dtype=int), 0.0)
    utility_users = checking_idx[rng.random(len(checking_idx)) < UTILITY_RATE * participation]
    scheduled("utilities", utility_users, rng.integers(1, 3, size=len(utility_users)), 0.08)
    subs_idx = np.flatnonzero(active & pop.account_type.is_("checking", "credit"))
    scheduled("subscription", subs_idx, rng.poisson(SUBSCRIPTION_MEAN * participation, size=len(subs_idx)), 0.0)
    return kept


# ------------------------------------------------------------------ ad hoc


def _account_blocks(counts: np.ndarray, target: int) -> list[tuple[int, int]]:
    """``(first, last)`` account ranges whose event counts sum to about ``target``."""
    if not len(counts) or counts.sum() == 0:
        return []
    cumulative = np.cumsum(counts)
    blocks = []
    first = 0
    while first < len(counts):
        last = int(np.searchsorted(cumulative, cumulative[first] - counts[first] + target, side="right"))
        last = max(last, first + 1)
        blocks.append((first, min(last, len(counts))))
        first = last
    return blocks


def adhoc_flows(
    rng: np.random.Generator,
    pop: Population,
    merchants: MerchantIndex,
    contacts: Contacts,
    budget: int,
    emit: Emit,
) -> None:
    """One-off card payments, transfers and wires, ``budget`` events across
    all accounts in proportion to their activity, produced a block of
    accounts at a time (see :data:`ADHOC_BLOCK_ROWS`)."""
    if budget <= 0:
        return
    weights = pop.account_weight
    anyone = cumulative_weights(weights / weights.sum())

    # The declaration allocates: the budget over accounts by activity, then
    # each account's events over the channels by what kind of account it is.
    counts = actor_counts(rng, weights, budget)
    actor_mix = PROCESS.actor_mix.model_copy(update={"shares": pop.rates.channel_mix})
    mix = actor_mix_matrix(actor_mix, pop.account_type.names)[pop.account_type.codes]
    pays, transfers, wires = split_by_mix(rng, counts, mix)
    del counts, mix

    # PAYS
    for first, last in _account_blocks(pays, PROCESS.block_events):
        src = np.repeat(np.arange(first, last), pays[first:last])
        if not len(src):
            continue
        merchant = merchants.choose_for_accounts(rng, src, None)
        amount = merchant_amounts(rng, pop, merchant, src)
        emit(PAYS, _events(src, merchant, amount, sample_timestamps(rng, pop, len(src), PAYS)))

    # TRANSFERS
    memo_weights = cumulative_weights(np.array(TRANSFER_MEMO_WEIGHTS) / sum(TRANSFER_MEMO_WEIGHTS))
    for first, last in _account_blocks(transfers, PROCESS.block_events):
        src = np.repeat(np.arange(first, last), transfers[first:last])
        if not len(src):
            continue
        share = CONTACT_RATE if pop.known_partner_share is None else pop.known_partner_share[src]
        known = rng.random(len(src)) < share
        dst = np.empty(len(src), dtype=np.int64)
        dst[known] = contacts.sample(rng, src[known])
        strangers = np.flatnonzero(~known)
        dst[strangers] = weighted_positions(rng, anyone, len(strangers))
        for _ in range(5):
            bad = np.flatnonzero(dst == src)
            if not len(bad):
                break
            dst[bad] = rng.integers(0, pop.n_accounts, size=len(bad))
        amount = transfer_amounts(rng, len(src)) * pop.income_factor(src)
        memo = weighted_positions(rng, memo_weights, len(src))
        emit(TRANSFERS, _events(src, dst, amount, sample_timestamps(rng, pop, len(src), TRANSFERS), memo=memo))

    # WIRES
    if pop.size("counterparty"):
        for first, last in _account_blocks(wires, PROCESS.block_events):
            src = np.repeat(np.arange(first, last), wires[first:last])
            if not len(src):
                continue
            dst = rng.integers(0, pop.size("counterparty"), size=len(src))
            amount = rng.lognormal(*WIRE_AMOUNT, size=len(src)) * pop.income_factor(src)
            stamps = sample_timestamps(rng, pop, len(src), WIRES, hours=BUSINESS_HOURS + 0.02)
            emit(WIRES, _events(src, dst, amount, stamps, memo=MEMOS.index("international transfer")))


def legitimate_transactions(
    rng: np.random.Generator,
    pop: Population,
    budget: int,
    emit: Emit,
    contacts: Contacts,
    merchants: MerchantIndex,
) -> None:
    """Every legitimate transaction, within ``budget`` events, a block at a time.

    Each block goes to ``emit``, which files the events that stand (an account a pattern stripped
    or opened late loses some) and returns how many, so nothing here holds a whole channel.
    """
    kept = recurring_flows(rng, pop, merchants, emit, recurring_participation(pop, budget))
    adhoc_flows(rng, pop, merchants, contacts, budget - kept, emit)
