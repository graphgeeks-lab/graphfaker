"""The rates a bank is drawn with: the assumed set the pack has always used, and a published set.

``FraudConfig.rates`` picks one. ``assumed`` is the default and changes nothing. ``published``
replaces the six rates that were furthest from published figures (``papers/quality/3-rates.md`` in the
project's notes has the comparison); the rest were close already, or have nothing published to check
them against, and are the same in both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rates:
    #: Ordinary transactions per account over 90 days.
    transactions_per_account: float
    #: Weights of checking, savings, business and credit accounts.
    account_type_weights: tuple[int, int, int, int]
    #: How active each kind of account is, relative to checking.
    account_activity: dict[str, float]
    #: Each kind of account's split of its one-off transactions between card payments, transfers and wires.
    channel_mix: dict[str, tuple[float, float, float]]
    #: Relative activity in each hour of the day, from midnight.
    hour_profile: tuple[float, ...]
    #: Share of households whose members share one phone number.
    household_phone_rate: float

    @property
    def hours(self) -> np.ndarray:
        return np.array(self.hour_profile)


def _bands(spans: list[tuple[int, int, float]]) -> tuple[float, ...]:
    """An hour profile from shares of the day in bands of hours, spread evenly inside each band."""
    hours = [0.0] * 24
    for start, end, share in spans:
        width = (end - start) % 24 or 24
        for h in range(width):
            hours[(start + h) % 24] = share / width
    return tuple(hours)


ASSUMED = Rates(
    transactions_per_account=9.0,
    account_type_weights=(55, 25, 8, 12),
    account_activity={"checking": 1.0, "savings": 0.15, "business": 2.5, "credit": 0.8},
    channel_mix={
        "checking": (0.70, 0.27, 0.03),
        "savings": (0.10, 0.85, 0.05),
        "business": (0.35, 0.50, 0.15),
        "credit": (0.97, 0.03, 0.00),
    },
    hour_profile=(0.2, 0.1, 0.08, 0.06, 0.06, 0.1, 0.3, 0.6, 0.9, 1.0, 1.1, 1.2,
                  1.4, 1.3, 1.1, 1.0, 1.1, 1.3, 1.5, 1.4, 1.1, 0.8, 0.5, 0.3),
    household_phone_rate=0.35,
)

PUBLISHED = Rates(
    # Fed Diary of Consumer Payment Choice 2025: 47 payments a person a month, about 40 not in cash,
    # so about 120 a quarter, or 87 an account at 1.4 accounts a customer.
    transactions_per_account=87.0,
    # About 80% of adults hold a credit card; the Fed Payments Study puts credit at about 35% of card
    # payments (2022). More credit accounts, used about as often as checking.
    account_type_weights=(50, 20, 8, 22),
    account_activity={"checking": 1.0, "savings": 0.15, "business": 2.5, "credit": 1.2},
    # Fedwire: 217M transfers in 2025 against about 200bn non-cash payments, so wires are about 0.1%.
    channel_mix={
        "checking": (0.70, 0.299, 0.001),
        "savings": (0.10, 0.898, 0.002),
        "business": (0.35, 0.64, 0.01),
        "credit": (0.97, 0.03, 0.00),
    },
    # ONS, card spending by time of day (Visa data), UK, 2024: morning 17.6%, lunchtime 29.7%,
    # afternoon 34.8%, evening 16.4%, night 0.8%. No US figure was found.
    hour_profile=_bands([(6, 11, 17.6), (11, 14, 29.7), (14, 18, 34.8), (18, 23, 16.4), (23, 6, 0.8)]),
    # CDC NHIS 2024: about 21% of adults live where there is a landline, the one clearly shared number.
    household_phone_rate=0.20,
)

RATES = {"assumed": ASSUMED, "published": PUBLISHED}
