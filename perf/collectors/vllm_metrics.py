"""Scrape vLLM's ``/metrics`` and archive every scrape verbatim.

Three things here are load-bearing:

* **Receive-corrected timestamps.** Prometheus text carries no timestamp, so the
  true instant lies in ``[t_send, t_recv]``. We store ``t_send + rtt/2`` and keep
  ``rtt_s`` so analysis can widen its error bars. A rising ``rtt_s`` is itself a
  signal: a slow ``/metrics`` means the engine loop is blocked.
* **Drain barriers.** Histogram diffs are only exact if no request straddles the
  boundary, so we quiesce the scheduler and then force an out-of-band scrape.
* **Raw archive.** Every scrape is written to ``raw/metrics/*.prom`` before it is
  parsed. When the parser turns out to be wrong six weeks later, this is the only
  recourse.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from perf.collectors import registry as R
from perf.collectors.promtext import Sample, parse

KNOWN_LABELS = ("model_name", "finished_reason", "reason", "le")


@dataclass
class Scrape:
    seq: int
    t_unix: float            # t_send + rtt/2
    t_mono_ns: int
    rtt_s: float
    kind: str                # "periodic" | "boundary"
    phase: str
    samples: list[Sample] = field(default_factory=list)
    text: str = ""

    @property
    def base_names(self) -> set[str]:
        return {s.base for s in self.samples}

    def gauge(self, name: str) -> float | None:
        for s in self.samples:
            if s.name == name:
                return s.value
        return None

    def counter_sum(self, name: str) -> float | None:
        vals = [s.value for s in self.samples if s.name == name]
        return sum(vals) if vals else None

    def buckets(self, metric: str) -> dict[float, float]:
        return {s.le: s.value for s in self.samples
                if s.base == metric and s.kind == "histogram_bucket" and s.le is not None}

    def hist_sum_count(self, metric: str) -> tuple[float | None, float | None]:
        s_val = c_val = None
        for s in self.samples:
            if s.base == metric and s.kind == "histogram_sum":
                s_val = s.value
            elif s.base == metric and s.kind == "histogram_count":
                c_val = s.value
        return s_val, c_val

    def rows(self, run_id: str) -> list[dict]:
        out = []
        for s in self.samples:
            extra = {k: v for k, v in s.labels.items() if k not in KNOWN_LABELS}
            out.append({
                "run_id": run_id, "scrape_seq": self.seq, "t_unix": self.t_unix,
                "t_mono_ns": self.t_mono_ns, "rtt_s": self.rtt_s,
                "scrape_kind": self.kind, "phase": self.phase,
                "metric": s.name, "kind": s.kind,
                "model_name": s.labels.get("model_name"),
                "le": s.le,
                "finished_reason": s.labels.get("finished_reason"),
                "reason": s.labels.get("reason"),
                "labels_extra": json.dumps(extra, sort_keys=True) if extra else None,
                "value": s.value,
            })
        return out


class MetricsScraper:
    def __init__(self, base_url: str, raw_dir: Path, archive: bool = True):
        self.base_url = base_url.rstrip("/")
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.archive = archive
        self.scrapes: list[Scrape] = []
        self.phase = "init"
        self._seq = 0
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "MetricsScraper":
        # one keep-alive connection: rtt then reflects the server, not TCP setup
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=httpx.Timeout(10.0),
                                         limits=httpx.Limits(max_connections=2))
        return self

    async def __aexit__(self, *exc) -> None:
        if self._client:
            await self._client.aclose()

    async def scrape(self, kind: str = "periodic") -> Scrape:
        assert self._client is not None, "use MetricsScraper as an async context manager"
        t_send = time.time()
        mono = time.monotonic_ns()
        resp = await self._client.get("/metrics")
        t_recv = time.time()
        text = resp.text
        sc = Scrape(seq=self._seq, t_unix=t_send + (t_recv - t_send) / 2,
                    t_mono_ns=mono, rtt_s=t_recv - t_send, kind=kind,
                    phase=self.phase, samples=list(parse(text)), text=text)
        self._seq += 1
        self.scrapes.append(sc)
        if self.archive:
            path = self.raw_dir / f"{sc.seq:06d}_{kind}.prom.gz"
            with gzip.open(path, "wt") as fh:
                fh.write(text)
        return sc

    async def check_contract(self) -> R.ContractReport:
        """Fail loudly now rather than produce blank columns later."""
        sc = await self.scrape(kind="boundary")
        return R.assert_contract(sc.base_names)

    async def drain(self, timeout_s: float = 60.0, poll_s: float = 0.1) -> tuple[bool, Scrape]:
        """Wait until the scheduler is quiesced, then force a boundary scrape.

        Returns ``(drained, boundary_scrape)``. A False means the caller must mark
        the run ``invalid_reasons += ["drain_timeout"]`` -- histogram diffs across
        a non-quiesced boundary are not exact.
        """
        deadline = time.monotonic() + timeout_s
        drained = False
        while time.monotonic() < deadline:
            sc = await self.scrape(kind="periodic")
            running = sc.gauge(R.NUM_RUNNING) or 0
            waiting = sc.gauge(R.NUM_WAITING) or 0
            if running == 0 and waiting == 0:
                drained = True
                break
            await asyncio.sleep(poll_s)
        return drained, await self.scrape(kind="boundary")

    def boundary_scrapes(self) -> list[Scrape]:
        return [s for s in self.scrapes if s.kind == "boundary"]

    def interval_summary(self) -> dict:
        ts = [s.t_unix for s in self.scrapes if s.kind == "periodic"]
        gaps = sorted(b - a for a, b in zip(ts, ts[1:]))
        rtts = sorted(s.rtt_s for s in self.scrapes)
        if not gaps:
            return {"n_scrapes": len(self.scrapes)}
        return {
            "n_scrapes": len(self.scrapes),
            "gap_p50_s": gaps[len(gaps) // 2],
            "gap_p99_s": gaps[min(len(gaps) - 1, int(0.99 * len(gaps)))],
            "rtt_p50_s": rtts[len(rtts) // 2],
            "rtt_p99_s": rtts[min(len(rtts) - 1, int(0.99 * len(rtts)))],
        }
