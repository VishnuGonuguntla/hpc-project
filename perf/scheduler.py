"""Drift-free periodic sampling.

A naive ``while True: work(); sleep(interval)`` drifts by however long ``work``
takes, so a 100 ms sampler quietly becomes a 130 ms sampler. Here the deadline
advances on the monotonic clock and overruns are skipped *and counted*, because a
sampler that silently fell behind is a silently wrong run.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class IntervalStats:
    requested_s: float
    achieved: list[float] = field(default_factory=list)
    skipped: int = 0

    def record(self, gap_s: float) -> None:
        self.achieved.append(gap_s)

    def summary(self) -> dict:
        if not self.achieved:
            return {"requested_s": self.requested_s, "n": 0, "skipped": self.skipped}
        s = sorted(self.achieved)
        return {
            "requested_s": self.requested_s,
            "n": len(s),
            "p50_s": s[len(s) // 2],
            "p99_s": s[min(len(s) - 1, int(0.99 * len(s)))],
            "max_s": s[-1],
            "skipped": self.skipped,
        }


async def periodic(interval_s: float, fn, stop: asyncio.Event,
                   stats: IntervalStats | None = None) -> IntervalStats:
    """Call ``fn()`` every ``interval_s`` until ``stop`` is set."""
    stats = stats or IntervalStats(requested_s=interval_s)
    deadline = time.monotonic()
    last = None
    while not stop.is_set():
        now = time.monotonic()
        if last is not None:
            stats.record(now - last)
        last = now
        res = fn()
        if asyncio.iscoroutine(res):
            await res
        deadline += interval_s
        delay = deadline - time.monotonic()
        while delay < 0:                      # overran: skip whole intervals
            stats.skipped += 1
            deadline += interval_s
            delay = deadline - time.monotonic()
        try:
            await asyncio.wait_for(stop.wait(), timeout=delay)
        except (asyncio.TimeoutError, TimeoutError):
            pass
    return stats
