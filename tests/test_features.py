import pytest

from features import Event, Update, as_of_join, auc, coverage, naive_join


def test_as_of_join_picks_value_at_event_time():
    updates = [Update("a", 10, 1.0), Update("a", 20, 2.0), Update("a", 30, 3.0)]
    events = [Event("a", 5), Event("a", 20), Event("a", 25), Event("a", 31)]
    assert as_of_join(events, updates) == [None, 2.0, 2.0, 3.0]


def test_naive_join_leaks_the_future():
    updates = [Update("a", 10, 1.0), Update("a", 30, 9.0)]
    events = [Event("a", 15)]
    assert as_of_join(events, updates) == [1.0]
    assert naive_join(events, updates) == [9.0]


def test_unknown_key_is_none():
    assert as_of_join([Event("zzz", 1)], [Update("a", 1, 1.0)]) == [None]
    assert naive_join([Event("zzz", 1)], [Update("a", 1, 1.0)]) == [None]


def test_multiple_keys_do_not_mix():
    updates = [Update("a", 1, 1.0), Update("b", 1, 2.0)]
    events = [Event("a", 5), Event("b", 5)]
    assert as_of_join(events, updates) == [1.0, 2.0]


def test_unsorted_updates_are_handled():
    updates = [Update("a", 30, 3.0), Update("a", 10, 1.0), Update("a", 20, 2.0)]
    assert as_of_join([Event("a", 25)], updates) == [2.0]


def test_auc_reference_values():
    assert auc([0, 1], [0.1, 0.9]) == pytest.approx(1.0)
    assert auc([0, 1], [0.9, 0.1]) == pytest.approx(0.0)
    assert auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    # positive outranks both negatives
    assert auc([1, 0, 0], [0.8, 0.6, 0.4]) == pytest.approx(1.0)
    # positive outranks one of two negatives
    assert auc([1, 0, 0], [0.6, 0.9, 0.2]) == pytest.approx(0.5)


def test_auc_ignores_none_scores():
    assert auc([1, 0], [None, 0.4]) == pytest.approx(0.5)


def test_coverage():
    assert coverage([1.0, None, 3.0]) == pytest.approx(2 / 3)
    assert coverage([]) == 0.0
