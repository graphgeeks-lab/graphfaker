"""Configuration for the fraud / AML domain pack.

The scale convention is gen-fraud-graph's so datasets are comparable:
``scale=1.0`` is ~10M accounts and ~90M transactions. Everything else is
derived from it.

``hardness`` controls how close injected typologies sit to legitimate
behaviour. Unlike a preset that merely asserts difficulty, the values here
are inputs to :func:`graphfaker.domains.fraud.hardness.hardness_report`,
which measures what a trivial detector can still see.
"""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from graphfaker.domains.fraud.rates import RATES, Rates
from graphfaker.schema.patterns import Camouflage, PatternCatalog, PatternSpec

Hardness = Literal["low", "medium", "high"]

#: Base sizes at scale 1.0.
BASE_ACCOUNTS = 10_000_000
BASE_TRANSACTIONS = 90_000_000
BASE_PATTERNS = 1_000

#: What the pack injects: every typology with its share of the budget and its
#: natural span in days before ``timing_spread_days`` stretches it, then the
#: three decoys, each naming the typology it imitates. The order is the order
#: patterns are allocated and injected, and it is part of what a seed
#: reproduces.
#:
#: The catalogue is the AMLworld set (fan-in, fan-out, gather-scatter,
#: scatter-gather, cycle, stack, bipartite) plus the behaviours banks file
#: suspicious activity reports on.
CATALOG = PatternCatalog(
    base=BASE_PATTERNS,
    floor=2,
    patterns=[
        PatternSpec(name="fan_in", share=0.14, span_days=2.0),
        PatternSpec(name="fan_out", share=0.12, span_days=1.0),
        PatternSpec(name="gather_scatter", share=0.10, span_days=3.0),
        PatternSpec(name="scatter_gather", share=0.10, span_days=3.0),
        PatternSpec(name="cycle", share=0.10, span_days=2.0),
        PatternSpec(name="stack", share=0.08, span_days=2.0),
        PatternSpec(name="bipartite", share=0.06, span_days=3.0),
        PatternSpec(name="structuring", share=0.10, span_days=10.0),
        PatternSpec(name="mule_network", share=0.08, span_days=1.0),
        PatternSpec(name="bust_out", share=0.06, span_days=60.0),
        PatternSpec(name="synthetic_identity", share=0.06, span_days=20.0),
        # Legitimate structures with the same shape, labelled as such. Money
        # does move in circles between honest people, and groups of friends
        # do all pay one person.
        PatternSpec(name="decoy_fan_in", imitates="fan_in", span_days=2.0),
        PatternSpec(name="decoy_fan_out", imitates="fan_out", span_days=1.0),
        PatternSpec(name="decoy_cycle", imitates="cycle", span_days=2.0),
    ],
)

#: The injectable typologies, in allocation order. Kept as a name because it
#: reads better than ``CATALOG.injected`` at the call sites that loop over it.
TYPOLOGIES = CATALOG.injected


class HardnessProfile(Camouflage):
    """What a hardness level does to injected patterns.

    ``amount_blend``: 0 keeps a typology's signature amounts (round, near a
    threshold, sentinel-like); 1 draws them from the legitimate amount
    distribution of the same channel, so amount alone carries no signal.

    ``timing_spread_days``: the window a pattern's steps are spread over. Tight
    windows (hours) are the classic tell; long windows bury the pattern under
    normal activity.

    ``ring_overlap``: probability a new pattern reuses an account already in
    one, producing overlapping rings.

    ``decoy_ratio``: legitimate structures that look like typologies
    (payroll fan-out, marketplace fan-in, supplier cycles), as a fraction of
    the fraud pattern count. Decoys are labelled in the truth as not fraud.

    ``activity_camouflage``: fraction of pattern accounts that also carry
    normal transaction activity at the population rate, so degree and volume
    do not single them out; pattern members are also recruited among active
    accounts in proportion to this.

    ``size_scale``: multiplier on pattern sizes (sources in a fan-in, hops in
    a chain). Degree is the one signal hardness cannot blend away: a collector
    with fifteen sources is an outlier in a population where a typical account
    has three partners a quarter. Smaller rings are how real launderers stay
    under the radar, and how ``high`` keeps degree from being a giveaway.

    ``attribute_blend``: 1 draws a fraud account's own attributes (age,
    type, status, balance) like everyone else's; 0 gives every one of them a
    risk profile (recently opened, business or checking, often dormant, low
    balance). In between, each fraud account gets the profile with
    probability ``1 - attribute_blend``. It only rewrites attributes: the
    transactions are the same at every value, so it moves how much an
    account's own features say without moving what the graph says. Every
    hardness level leaves it at 1; set it with ``FraudConfig.attribute_blend``.

    ``silent_mules``: what happens to the ordinary business of a pattern account that is not
    camouflaged. True: it loses all of it, so it does nothing but the pattern. In a busy bank that
    makes it the quietest account there, which is easy to find and is meant to be, at ``low``.
    False: its patterns take the place of as much business as they add, so being quiet doesn't
    give it away.
    """

    attribute_blend: float = Field(default=1.0, ge=0.0, le=1.0)
    silent_mules: bool = False

    #: The dials are :class:`~graphfaker.schema.patterns.Camouflage`; these
    #: names are what a fraud reader calls them. ``amount_blend`` is the
    #: signature blend, because in a bank the signature is the amount.
    @property
    def amount_blend(self) -> float:
        return self.signature_blend

    @property
    def timing_spread_days(self) -> float:
        return self.timing_spread

    @property
    def ring_overlap(self) -> float:
        return self.overlap


#: Typologies that only appear in the last third of the period when ``drift`` is on: new schemes.
LATE_TYPOLOGIES = ("bust_out", "synthetic_identity", "mule_network")


HARDNESS_PROFILES: dict[str, HardnessProfile] = {
    "low": HardnessProfile(
        signature_blend=0.0,
        timing_spread=0.1,
        overlap=0.0,
        decoy_ratio=0.0,
        activity_camouflage=0.0,
        silent_mules=True,
        size_scale=1.0,
    ),
    "medium": HardnessProfile(
        signature_blend=0.5,
        timing_spread=3.0,
        overlap=0.2,
        decoy_ratio=0.5,
        activity_camouflage=0.6,
        size_scale=0.75,
    ),
    "high": HardnessProfile(
        signature_blend=0.9,
        timing_spread=14.0,
        overlap=0.4,
        decoy_ratio=1.0,
        activity_camouflage=1.0,
        size_scale=0.5,
    ),
}


class FraudConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    #: ``1.0`` = ~10M accounts / ~90M transactions (gen-fraud-graph convention).
    scale: float = Field(default=0.001, gt=0.0)
    hardness: Hardness = "medium"
    #: Transaction period.
    period_start: dt.date = dt.date(2024, 1, 1)
    period_days: int = Field(default=90, ge=7)
    locale: str = "en_US"
    currency: str = "USD"
    #: Reporting threshold structuring stays under (USD CTR threshold).
    reporting_threshold: float = 10_000.0
    #: Override the number of patterns per typology. ``None`` derives them
    #: from scale with the shares in :data:`CATALOG`.
    patterns: dict[str, int] | None = None
    #: Latent regions; attributes and partner choice are conditioned on them.
    regions: int = Field(default=8, ge=1)
    #: Override the hardness level's ``attribute_blend``: how much fraud
    #: accounts' own attributes look like everyone else's (see
    #: :class:`HardnessProfile`). ``None`` keeps the level's value.
    attribute_blend: float | None = Field(default=None, ge=0.0, le=1.0)
    #: How much fraud shows in how often an account transacts and with how many partners. At 0, not at
    #: all; at 1, accounts in fraud patterns do five times their usual ordinary business, mostly with
    #: new partners. AMLworld's laundering shows mainly this way; 0 keeps the signal in amounts.
    count_signal: float = Field(default=0.0, ge=0.0, le=1.0)
    #: How much fraud changes over the period. At 0, not at all. Above it, three typologies
    #: (:data:`LATE_TYPOLOGIES`) appear only in the last third, and planted amounts look more like
    #: ordinary ones as the period goes on, by ``drift`` from start to end. Look-alikes don't change.
    drift: float = Field(default=0.0, ge=0.0, le=1.0)
    #: Which rates the bank is drawn with: ``assumed``, as the pack always has, or ``published``, which
    #: replaces the six furthest from published figures (see :mod:`graphfaker.domains.fraud.rates`):
    #: about 87 transactions an account in 90 days, far fewer wires, a daytime spread of hours, more
    #: credit cards and fewer shared phones.
    rates: Literal["assumed", "published"] = "assumed"
    #: How busy the bank is: transactions per account over the period. ``None`` keeps the
    #: convention's 9. Raising it adds ordinary activity; the accounts and the number of patterns
    #: stay the same, so the fraud is a smaller share of the transactions.
    transactions_per_account: float | None = Field(default=None, gt=0.0)
    #: Tight rings of quiet accounts trading among themselves, per 10,000 accounts (0, the default, adds
    #: none). Each ring is 6 to 12 of the least active accounts, most pairs of which transact, like the
    #: gambling and collusion rings in real transaction graphs; honest "friend circles" of the same shape
    #: are added at the level's ``decoy_ratio``. Drawn after every other pattern, so 0 leaves a bank
    #: exactly as it was.
    collusion_rings: float = Field(default=0.0, ge=0.0)

    # ---------------------------------------------------------------- derived

    @property
    def num_accounts(self) -> int:
        return max(200, round(BASE_ACCOUNTS * self.scale))

    @property
    def num_customers(self) -> int:
        # ~1.4 accounts per customer.
        return max(150, round(self.num_accounts / 1.4))

    @property
    def num_merchants(self) -> int:
        # Roughly one merchant per fifty accounts; a card network sees far
        # more merchants than a naive "a few big shops" model suggests, and
        # too few per region makes category mix a spurious regional signal.
        return max(200, int(self.num_accounts * 0.02))

    @property
    def num_devices(self) -> int:
        # Most customers have one device, some two, households share.
        return max(120, int(self.num_customers * 1.15))

    @property
    def num_counterparties(self) -> int:
        return max(20, int(self.num_accounts * 0.002))

    @property
    def num_transactions(self) -> int:
        if self.transactions_per_account is not None:
            return max(2_000, round(self.num_accounts * self.transactions_per_account))
        if self.rates != "assumed":
            per_account = self.rate_set.transactions_per_account * self.period_days / 90
            return max(2_000, round(self.num_accounts * per_account))
        return max(2_000, round(BASE_TRANSACTIONS * self.scale))

    @property
    def num_patterns(self) -> int:
        if self.patterns is not None:
            return sum(self.patterns.values())
        # At least two of every typology, so small datasets still cover the
        # catalog; gen-fraud-graph's floor of 10 would leave most at zero.
        return CATALOG.total(self.scale)

    @property
    def num_collusion_rings(self) -> int:
        return round(self.collusion_rings * self.num_accounts / 10_000)

    @property
    def pattern_counts(self) -> dict[str, int]:
        if self.patterns is not None:
            return {name: self.patterns.get(name, 0) for name in TYPOLOGIES}
        return CATALOG.counts(self.num_patterns)

    @property
    def rate_set(self) -> Rates:
        return RATES[self.rates]

    @property
    def profile(self) -> HardnessProfile:
        profile = HARDNESS_PROFILES[self.hardness]
        if self.attribute_blend is not None:
            profile = profile.model_copy(update={"attribute_blend": self.attribute_blend})
        return profile

    @property
    def period_end(self) -> dt.date:
        return self.period_start + dt.timedelta(days=self.period_days)

    @model_validator(mode="after")
    def _known_typologies(self) -> FraudConfig:
        if self.patterns:
            unknown = set(self.patterns) - set(TYPOLOGIES)
            if unknown:
                raise ValueError(f"unknown typologies: {sorted(unknown)}")
        return self
