"""Capture a real server's ``/metrics`` as a permanent fixture (Stage 2).

The mock server's ``/metrics`` was written by us, so it agrees with the parser we
wrote to read it. That proves the plumbing and nothing about the metric *names*.
Freezing a snapshot from a real vLLM makes a version upgrade fail a test loudly,
which is the point.
"""
from __future__ import annotations

import json
from pathlib import Path

import httpx

from perf.collectors import registry as R
from perf.collectors.promtext import parse
from perf.ingest.histdiff import le_set_hash


def capture(base_url: str, out_dir: Path | str = "tests/data") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=30.0) as c:
        text = c.get("/metrics").text
        try:
            version = c.get("/version").json()
        except Exception:                                   # noqa: BLE001
            version = None

    (out_dir / "metrics_real.prom").write_text(text)
    samples = list(parse(text))
    names = sorted({s.base for s in samples})

    buckets = {}
    for metric in R.DIFFED_HISTOGRAMS:
        b = {s.le: s.value for s in samples
             if s.base == metric and s.kind == "histogram_bucket" and s.le is not None}
        if b:
            buckets[metric] = {"n_edges": len(b), "le_set_hash": le_set_hash(b),
                               "edges": [("inf" if e == float("inf") else e)
                                         for e in sorted(b)]}

    report = R.check(set(names))
    snapshot = {
        "base_url": base_url,
        "server_version": version,
        "metric_names": names,
        "histogram_bucket_edges": buckets,
        "contract": {
            "ok": report.ok,
            "missing_required": report.missing_required,
            "deprecated_seen": report.deprecated_seen,
            "optional_absent": report.optional_absent,
        },
    }
    (out_dir / "metrics_snapshot.json").write_text(json.dumps(snapshot, indent=2))
    return snapshot
