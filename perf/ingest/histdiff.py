"""Diff cumulative Prometheus histograms into per-phase distributions.

``/metrics`` histograms are cumulative since server start, so a per-run
distribution requires snapshot-and-diff. Two rules make the result exact rather
than approximate:

1. Snapshots are taken at **drain barriers** -- the scheduler is quiesced, so no
   request straddles the boundary and the bracket error is zero.
2. A negative delta is a **counter reset**, never rounding. It is raised, not
   clamped, because clamping turns a restarted server or two replicas behind one
   port into plausible-looking numbers.

Percentiles from buckets are *interval* estimates. We emit lower/upper/interp
rather than one number pretending to precision.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

Buckets = dict[float, float]        # le -> cumulative count

PERCENTILES = (50, 90, 95, 99)


class CounterResetError(RuntimeError):
    """A cumulative series went backwards: the server restarted, or two replicas."""


class HistogramInvariantError(RuntimeError):
    """A histogram snapshot is internally inconsistent."""


def le_set_hash(buckets: Buckets) -> str:
    """Hash of the bucket edges. Refuse cross-run percentile compares if it differs."""
    edges = ",".join("inf" if math.isinf(le) else repr(le) for le in sorted(buckets))
    return hashlib.blake2s(edges.encode()).hexdigest()[:12]


def check_cumulative(buckets: Buckets, label: str = "snapshot") -> None:
    """Cumulative counts must be non-decreasing in ``le``."""
    prev = -math.inf
    for le in sorted(buckets):
        v = buckets[le]
        if v < prev - 1e-9:
            raise HistogramInvariantError(
                f"{label}: cumulative count decreases at le={le} ({prev} -> {v})")
        prev = v


@dataclass
class HistWindow:
    """One histogram's distribution over one phase."""

    metric: str
    n: float
    sum_s: float
    per_bucket: dict[float, float] = field(default_factory=dict)
    le_set_hash: str = ""

    @property
    def mean_s(self) -> float | None:
        """Exact, unlike any bucket-derived statistic."""
        return self.sum_s / self.n if self.n > 0 else None

    def percentile(self, q: float) -> tuple[float | None, float | None, float | None]:
        """Return ``(lower, upper, interp)`` bounds for the q-th percentile.

        ``upper`` is ``inf`` when the target falls in the ``+Inf`` bucket -- the
        estimate is genuinely unbounded above and we say so.
        """
        if self.n <= 0:
            return None, None, None
        target = self.n * q / 100.0
        edges = sorted(self.per_bucket)
        cum = 0.0
        prev_edge = 0.0
        for le in edges:
            count = self.per_bucket[le]
            if cum + count >= target - 1e-9:
                lower, upper = prev_edge, le
                if math.isinf(le):
                    return lower, math.inf, math.inf
                frac = (target - cum) / count if count > 0 else 0.0
                return lower, upper, lower + frac * (upper - lower)
            cum += count
            prev_edge = le
        return prev_edge, math.inf, math.inf

    def to_row(self) -> dict:
        row = {"metric": self.metric, "n": self.n, "sum_s": self.sum_s,
               "mean_s": self.mean_s, "le_set_hash": self.le_set_hash}
        for q in PERCENTILES:
            lo, hi, mid = self.percentile(q)
            row[f"p{q}_lower"], row[f"p{q}_upper"], row[f"p{q}_interp"] = lo, hi, mid
        return row


def diff(metric: str, before: Buckets, after: Buckets,
         sum_before: float, sum_after: float,
         count_before: float, count_after: float) -> HistWindow:
    """Diff two boundary snapshots of one histogram, asserting every invariant."""
    if set(before) != set(after):
        raise HistogramInvariantError(
            f"{metric}: bucket edges changed between snapshots "
            f"(did the server restart on a different version?)")
    check_cumulative(before, f"{metric}/before")
    check_cumulative(after, f"{metric}/after")

    d_sum, d_n = sum_after - sum_before, count_after - count_before
    if d_sum < -1e-9 or d_n < -1e-9:
        raise CounterResetError(f"{metric}: sum or count went backwards "
                                f"(dsum={d_sum}, dn={d_n}) -- counter reset")

    cumulative: Buckets = {}
    for le in sorted(before):
        delta = after[le] - before[le]
        if delta < -1e-9:
            raise CounterResetError(f"{metric}: bucket le={le} went backwards "
                                    f"({before[le]} -> {after[le]}) -- counter reset")
        cumulative[le] = max(delta, 0.0)

    inf_total = cumulative.get(math.inf)
    if inf_total is not None and abs(inf_total - d_n) > 1e-6:
        raise HistogramInvariantError(
            f"{metric}: +Inf bucket delta ({inf_total}) != count delta ({d_n})")

    per_bucket, prev = {}, 0.0
    for le in sorted(cumulative):
        per_bucket[le] = cumulative[le] - prev
        prev = cumulative[le]

    return HistWindow(metric=metric, n=d_n, sum_s=d_sum,
                      per_bucket=per_bucket, le_set_hash=le_set_hash(before))


def diff_counter(name: str, before: float | None, after: float | None) -> float | None:
    """Delta of a monotone counter, raising on a reset."""
    if before is None or after is None:
        return None
    d = after - before
    if d < -1e-9:
        raise CounterResetError(f"{name}: counter went backwards ({before} -> {after})")
    return d
