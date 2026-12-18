"""Histogram diffing: the arithmetic the whole stack's correctness rests on."""
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from perf.ingest.histdiff import (CounterResetError, HistogramInvariantError,
                                  diff, diff_counter, le_set_hash)

EDGES = [0.1, 0.5, 1.0, math.inf]


def _cumulative(per_bucket):
    out, run = {}, 0.0
    for le, n in zip(EDGES, per_bucket):
        run += n
        out[le] = run
    return out


def test_exact_mean_and_count():
    before = _cumulative([300, 500, 180, 20])
    after = _cumulative([420, 800, 360, 40])
    w = diff("m", before, after, 410.0, 1000.0, 1000.0, 1620.0)
    assert w.n == 620
    assert w.mean_s == pytest.approx((1000.0 - 410.0) / 620)
    assert sum(w.per_bucket.values()) == pytest.approx(620)


def test_percentile_is_an_interval_not_a_point():
    # 30 obs <= 0.1, 80 <= 0.5: the median lands strictly inside the second bucket,
    # so the honest answer is the interval (0.1, 0.5], not a single number.
    before = _cumulative([0, 0, 0, 0])
    after = _cumulative([30, 50, 20, 0])
    w = diff("m", before, after, 0.0, 10.0, 0.0, 100.0)
    lo, hi, mid = w.percentile(50)
    assert lo == 0.1 and hi == 0.5
    assert lo <= mid <= hi


def test_percentile_at_a_bucket_boundary():
    # 50 of 100 obs <= 0.1 means p50 <= 0.1: the interval starts at zero.
    before = _cumulative([0, 0, 0, 0])
    after = _cumulative([50, 50, 0, 0])
    w = diff("m", before, after, 0.0, 10.0, 0.0, 100.0)
    lo, hi, _ = w.percentile(50)
    assert (lo, hi) == (0.0, 0.1)


def test_percentile_in_inf_bucket_is_unbounded():
    """An honest answer: if the target lands in +Inf, the upper bound is infinite."""
    before = _cumulative([0, 0, 0, 0])
    after = _cumulative([10, 10, 10, 70])
    w = diff("m", before, after, 0.0, 500.0, 0.0, 100.0)
    lo, hi, mid = w.percentile(99)
    assert math.isinf(hi) and math.isinf(mid)


def test_counter_reset_raises_and_is_not_clamped():
    before = _cumulative([300, 500, 180, 20])
    after = _cumulative([10, 20, 5, 1])
    with pytest.raises(CounterResetError):
        diff("m", before, after, 410.0, 5.0, 1000.0, 36.0)


def test_bucket_edge_change_raises():
    before = _cumulative([1, 1, 1, 1])
    with pytest.raises(HistogramInvariantError):
        diff("m", before, {0.2: 1.0, math.inf: 2.0}, 0, 1, 0, 2)


def test_inf_bucket_must_equal_count_delta():
    before = _cumulative([300, 500, 180, 20])
    after = _cumulative([420, 800, 360, 40])
    with pytest.raises(HistogramInvariantError):
        diff("m", before, after, 410.0, 1000.0, 1000.0, 1619.0)   # off by one


def test_non_monotone_snapshot_raises():
    bad = {0.1: 10.0, 0.5: 5.0, 1.0: 20.0, math.inf: 25.0}
    with pytest.raises(HistogramInvariantError):
        diff("m", bad, bad, 0, 0, 0, 0)


def test_counter_diff_raises_on_reset():
    assert diff_counter("c", 10.0, 25.0) == 15.0
    assert diff_counter("c", None, 25.0) is None
    with pytest.raises(CounterResetError):
        diff_counter("c", 25.0, 10.0)


def test_le_set_hash_detects_edge_change():
    assert le_set_hash({0.1: 1, math.inf: 2}) == le_set_hash({0.1: 9, math.inf: 9})
    assert le_set_hash({0.1: 1, math.inf: 2}) != le_set_hash({0.2: 1, math.inf: 2})


@settings(max_examples=200, deadline=None)
@given(st.lists(st.integers(min_value=0, max_value=500), min_size=4, max_size=4),
       st.lists(st.integers(min_value=0, max_value=500), min_size=4, max_size=4))
def test_property_any_monotone_pair_gives_valid_deltas(base, growth):
    """Arbitrary monotone cumulative pairs in -> non-negative, +Inf-consistent out."""
    before = _cumulative(base)
    after = _cumulative([b + g for b, g in zip(base, growth)])
    n_before, n_after = before[math.inf], after[math.inf]
    w = diff("m", before, after, 0.0, float(n_after - n_before), n_before, n_after)
    assert all(v >= 0 for v in w.per_bucket.values())
    assert sum(w.per_bucket.values()) == pytest.approx(w.n)
    assert w.n == pytest.approx(sum(growth))


def test_littles_law_uses_the_requests_span_not_the_whole_window():
    """Agent traffic: 2 requests in flight for 10 s inside a 30 s measure window (job 1922944)."""
    import pandas as pd
    from perf.analysis.derive import Derived, littles_law
    requests = pd.DataFrame({"success": [True, True], "t_send_unix": [100.0, 100.0],
                             "t_last_token_unix": [110.0, 110.0], "e2e_s": [10.0, 10.0]})
    t = [float(x) for x in range(90, 121)]  # one scrape per second over the window 90..120
    server = pd.DataFrame({"t_unix": t, "num_requests_running": [2.0 if 100 <= x <= 110 else 0.0 for x in t],
                           "num_requests_waiting": 0.0})
    d = Derived()
    littles_law(requests, server, (90.0, 120.0), d, server_mean_e2e_s=10.0)
    assert d.values["concurrency_server_inflight"] == 2.0
    assert d.values["littles_law_residual"] == 0.0
