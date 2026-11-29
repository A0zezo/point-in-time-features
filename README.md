# point-in-time-features

A feature join that only uses data available at the moment of the event, and a measurement
of what happens when you get it wrong. This is the most common silent bug in an offline ML
pipeline: train on a table of "latest" feature values, then wonder why production disagrees.

```
python demo.py
python -m pytest -q      # 8 passed in 0.01s
```

## The two joins

- `as_of_join(events, updates)` - for each event, the value of the latest update with
  `update.ts <= event.ts`. Binary search over a per-key sorted timeline; `None` when no update
  exists yet.
- `naive_join(events, updates)` - the latest value per key, regardless of time. Kept in the
  repo so the leak can be measured instead of argued about.

## Real output (`python demo.py`)

```
events=800  updates=4415  positive rate=0.496
coverage  point-in-time=100.0%  naive=100.0%

offline AUC, point-in-time join : 0.5163
offline AUC, naive latest join : 0.8098

events where the two joins disagree: 800/800
mean absolute gap between joined values: 1.107
```

800 users, a feature re-measured every ~6 days, and a label that depends on the *final* value
in the window. The honest join gives AUC 0.52, i.e. no signal, which is the truth: at event
time you could not have known. The leaky join gives 0.81, and that is exactly the model that
would ship, look great offline, and fail in production. Every event disagrees between the two
joins, with a mean gap of about 1.1 standard deviations of the feature.

## API

`Event(key, ts, label)`, `Update(key, ts, value)`, `as_of_join`, `naive_join`, `auc`
(rank-based, ties averaged), `coverage`.

## Limits

- Pure Python lists and a linear scan per key: correct and readable, not built for millions of
  rows. The same logic is a window function in SQL (`last_value ... IGNORE NULLS` over an
  ordered frame) or a `merge_asof` in pandas.
- Timestamps are floats in whatever unit you choose; be consistent.
- Only one feature table per call; multi-table joins compose by calling it per table.
- `auc` handles `None` by dropping the row, so compare coverage before comparing AUC.

## Files

| file | purpose |
| --- | --- |
| `features.py` | as-of join, naive join, AUC, coverage |
| `demo.py` | synthetic leak demonstration printed above |
| `tests/test_features.py` | boundary timestamps, unsorted updates, key isolation, AUC references |
