"""A feature that drifts over time, and a label that depends on the future value.

This is the classic leak: the model is trained on whatever the feature table
holds at training time, which is the *latest* value, while at prediction time it
only has the value as of the event. The offline AUC below is the difference.
"""
import random

from features import Event, Update, as_of_join, auc, coverage, naive_join

rng = random.Random(7)
N_USERS = 800
DAY = 86400.0
HORIZON = 30 * DAY

events: list[Event] = []
updates: list[Update] = []

for u in range(N_USERS):
    key = f"user-{u:04d}"
    # feature: a fast-moving score, re-measured every ~6 days (mean-reverting,
    # so the value at event time says little about the value a week later)
    t = 0.0
    value = rng.gauss(0, 1)
    hist: list[tuple[float, float]] = []
    while t < HORIZON:
        t += rng.uniform(4, 8) * DAY
        value = 0.2 * value + rng.gauss(0, 1)
        updates.append(Update(key, t, value))
        hist.append((t, value))
    if not hist:
        continue
    # the event happens mid-history; the label depends on the value AFTER it
    cut = rng.randrange(1, len(hist))
    event_ts = hist[cut][0] - 1.0
    future_value = hist[-1][1]
    p = 1 / (1 + (2.718281828 ** (-1.4 * future_value)))
    label = 1 if rng.random() < p else 0
    events.append(Event(key, event_ts, label))

labels = [e.label for e in events]
pit = as_of_join(events, updates)
leaky = naive_join(events, updates)

print(f"events={len(events)}  updates={len(updates)}  positive rate={sum(labels)/len(labels):.3f}")
print(f"coverage  point-in-time={coverage(pit):.1%}  naive={coverage(leaky):.1%}")
print()
print(f"offline AUC, point-in-time join : {auc(labels, pit):.4f}")
print(f"offline AUC, naive latest join : {auc(labels, leaky):.4f}")
print()
diff = [l - p for l, p in zip(leaky, pit) if l is not None and p is not None]
print(f"events where the two joins disagree: {sum(abs(d) > 1e-9 for d in diff)}/{len(diff)}")
print(f"mean absolute gap between joined values: {sum(abs(d) for d in diff)/len(diff):.3f}")
