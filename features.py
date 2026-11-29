"""Point-in-time feature joins, and a demo of the leakage they prevent.

The rule: a feature value attached to an event may only use data that existed at
or before the event's timestamp. A plain "latest value" join silently uses the
future, which inflates offline metrics and then collapses in production.

`as_of_join` implements the correct join for a small dataset (a sorted scan per
key). `naive_join` is the wrong one, kept so the difference can be measured.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    key: str
    ts: float
    label: int = 0


@dataclass(frozen=True)
class Update:
    key: str
    ts: float
    value: float


def as_of_join(events: list[Event], updates: list[Update]) -> list[float | None]:
    """For each event, the value of the latest update with update.ts <= event.ts."""
    by_key: dict[str, list[Update]] = {}
    for u in updates:
        by_key.setdefault(u.key, []).append(u)
    times: dict[str, list[float]] = {}
    vals: dict[str, list[float]] = {}
    for k, ups in by_key.items():
        ups.sort(key=lambda u: u.ts)
        times[k] = [u.ts for u in ups]
        vals[k] = [u.value for u in ups]

    out: list[float | None] = []
    for e in events:
        ts_list = times.get(e.key)
        if not ts_list:
            out.append(None)
            continue
        i = bisect_right(ts_list, e.ts) - 1
        out.append(vals[e.key][i] if i >= 0 else None)
    return out


def naive_join(events: list[Event], updates: list[Update]) -> list[float | None]:
    """For each event, the latest update for that key regardless of time (leaky)."""
    latest: dict[str, Update] = {}
    for u in updates:
        cur = latest.get(u.key)
        if cur is None or u.ts > cur.ts:
            latest[u.key] = u
    return [latest[e.key].value if e.key in latest else None for e in events]


def auc(labels: list[int], scores: list[float]) -> float:
    """Rank-based AUC with ties handled by average ranks."""
    pairs = [(s, y) for s, y in zip(scores, labels) if s is not None]
    if not pairs:
        return 0.5
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ordered = sorted(pairs, key=lambda p: p[0])
    ranks = [0.0] * len(ordered)
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][0] == ordered[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    rank_sum_pos = sum(r for r, (_, y) in zip(ranks, ordered) if y == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def coverage(values: list[float | None]) -> float:
    return sum(v is not None for v in values) / len(values) if values else 0.0
