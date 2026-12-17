"""Events as integers, filed by day.

A transaction written out (two ids, a transaction id and a memo, all text) takes about three times
the memory it does as numbers. A pack that makes tens of millions of them keeps each as a
:data:`EVENT` record until the last step, and files it here under the day it happened. A day is
then small enough to sort, number and write on its own, so the days can be worked on in parallel,
and the whole period never has to be in memory at once: given a directory, the store keeps the
records on disk.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import polars as pl

DAY_US = 86_400_000_000

#: One transaction. ``source`` and ``target`` are row positions in their node tables, ``stamp`` is
#: microseconds since 1970 and ``memo`` is a position in the pack's list of memos. A pack whose
#: events hold something else gives the store its own record, which must have a ``stamp``.
EVENT = np.dtype(
    [("stamp", "<i8"), ("amount", "<f8"), ("source", "<i4"), ("target", "<i4"), ("memo", "u1"), ("recurring", "?")]
)

#: Threads for work that releases the interpreter lock (searching, sorting, writing). It never
#: changes a result: random numbers are always drawn in one thread, in one order.
THREADS = max(1, min(8, os.cpu_count() or 1))

#: Events written out as text at once. It bounds how many days are in flight, and with them the
#: memory: a row is about 200 bytes while it is being sorted and written out.
ROWS_IN_FLIGHT = 16_000_000

T = TypeVar("T")
R = TypeVar("R")


class EventStore:
    """Events by channel and day, in memory or, given ``directory``, on disk.

    Within a channel and day, events keep the order they were added in, so ties in time are
    broken the same way wherever the store lives.
    """

    def __init__(self, start: np.datetime64, days: int, directory: Path | None = None, dtype: np.dtype = EVENT):
        self.start = int(start.astype("datetime64[us]").astype(np.int64))
        self.days = days
        self.directory = directory
        self.dtype = dtype
        self._parts: dict[str, list[tuple[np.ndarray | Path, np.ndarray]]] = {}

    def day_of(self, events: np.ndarray) -> np.ndarray:
        """Which day of the period each event (or bare stamp) is filed under."""
        stamps = events["stamp"] if events.dtype == self.dtype else events
        return np.clip((stamps - self.start) // DAY_US, 0, self.days - 1).astype(np.int32)

    def add(self, channel: str, events: np.ndarray) -> None:
        if not len(events):
            return
        day = self.day_of(events)
        bounds = np.concatenate([[0], np.cumsum(np.bincount(day, minlength=self.days))])
        # Sixteen-bit integers are sorted by radix, about ten times faster.
        events = events[np.argsort(day.astype(np.uint16) if self.days <= 1 << 16 else day, kind="stable")]
        parts = self._parts.setdefault(channel, [])
        if self.directory is None:
            parts.append((events, bounds))
            return
        path = self.directory / f"{channel}-{len(parts)}.events"
        events.tofile(path)
        parts.append((path, bounds))

    def count(self, channel: str) -> np.ndarray:
        """Events on each day."""
        return sum((np.diff(bounds) for _, bounds in self._parts.get(channel, [])), np.zeros(self.days, dtype=np.int64))

    def day(self, channel: str, day: int) -> np.ndarray:
        """The channel's events on ``day``, in the order they were added."""
        found = []
        for part, bounds in self._parts.get(channel, []):
            first, last = int(bounds[day]), int(bounds[day + 1])
            if first == last:
                continue
            if isinstance(part, Path):
                found.append(np.fromfile(part, dtype=self.dtype, count=last - first, offset=first * self.dtype.itemsize))
            else:
                found.append(part[first:last])
        return np.concatenate(found) if found else np.empty(0, dtype=self.dtype)

    def in_time_order(self, day: int, channels: Iterable[str]) -> Iterator[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
        """Each channel's events on ``day`` in time order, as ``(channel, events, rows, at)``.

        ``rows`` is where each event was in :meth:`day`, and ``at`` its place in time among the
        day's events in every channel. Ties keep channel order, then the order they were added in.
        """
        blocks = {channel: self.day(channel, day) for channel in channels}
        order = np.argsort(np.concatenate([block["stamp"] for block in blocks.values()]), kind="stable")
        first = 0
        for channel, block in blocks.items():
            if len(block):
                at = np.flatnonzero((order >= first) & (order < first + len(block)))
                rows = order[at] - first
                first += len(block)
                yield channel, block[rows], rows, at


def weighted_positions(rng: np.random.Generator, cumulative: np.ndarray, size: int) -> np.ndarray:
    """``rng.choice(len(p), size=size, p=p)`` for a prepared :func:`cumulative_weights`.

    The same numbers in the same order: one draw per pick, then a search. The search is most of the
    time when there are millions of weights, and it is the part that can be split between threads.
    """
    draws = rng.random(size)
    if size < 100_000 or THREADS == 1:
        return cumulative.searchsorted(draws, side="right")
    out = np.empty(size, dtype=np.int64)
    edges = np.linspace(0, size, THREADS + 1).astype(np.int64)

    def search(i: int) -> None:
        out[edges[i] : edges[i + 1]] = cumulative.searchsorted(draws[edges[i] : edges[i + 1]], side="right")

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(search, range(THREADS)))
    return out


def cumulative_weights(p: np.ndarray) -> np.ndarray:
    """What ``Generator.choice`` builds from ``p`` on every call, built once."""
    cumulative = np.cumsum(p, dtype=np.float64)
    cumulative /= cumulative[-1]
    return cumulative


def weighted_distinct(rng: np.random.Generator, cumulative: np.ndarray, p: np.ndarray, size: int) -> np.ndarray:
    """``rng.choice(len(p), size=size, replace=False, p=p)`` for prepared :func:`cumulative_weights`.

    The same numbers in the same order. ``choice`` checks and sums every weight on every call, which
    is nearly all of its time when a few are picked from thousands; the weights are only touched here
    when a pick repeats. ``p`` need not add up to one, but must have ``size`` values above zero.
    """
    found = np.empty(0, dtype=np.int64)
    while True:
        new = cumulative.searchsorted(rng.random(size - len(found)), side="right")
        _, first = np.unique(new, return_index=True)
        found = np.concatenate([found, new[np.sort(first)]])
        if len(found) == size:
            return found
        left = p / p.sum()
        left[found] = 0
        cumulative = cumulative_weights(left)


def joined(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """The frames as one, a column at a time, so the second copy in memory is one column.
    ``frames`` is emptied."""
    columns = pl.concat(frames, rechunk=False).get_columns()
    frames.clear()
    for i in range(len(columns)):
        columns[i] = columns[i].rechunk()
    return pl.DataFrame(columns)


def in_order(work: Callable[[T], R], items: Iterable[T], threads: int = THREADS) -> Iterator[R]:
    """``map`` over threads, results in order, never more than ``threads`` of them waiting.

    ``Executor.map`` starts everything at once and keeps every finished result until it is asked
    for, which would put the whole period back in memory.
    """
    items = iter(items)
    with ThreadPoolExecutor(threads) as pool:
        waiting: list[Any] = [pool.submit(work, item) for item in islice(items, threads)]
        while waiting:
            result = waiting.pop(0).result()
            waiting.extend(pool.submit(work, item) for item in islice(items, 1))
            yield result
