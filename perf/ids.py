"""Run identity and run-directory layout: the single source of truth for paths.

Layout mirrors the `void-agents` convention on the `pipeline` branch so artifacts
from both projects can sit in one `runs/` tree:

    runs/<YYYY-MM-DD>/<HH-MM-SS>_<model>_<workload>_<spec_hash>/

`spec_hash` is derived from the resolved run spec, so "same config, different
time" is detectable and a sweep produces one distinct hash per cell.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SPEC_HASH_LEN = 8


def canonical_json(obj: Any) -> str:
    """Stable JSON for hashing: sorted keys, no insignificant whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def spec_hash(spec: Any) -> str:
    digest = hashlib.blake2s(canonical_json(spec).encode()).hexdigest()
    return digest[:SPEC_HASH_LEN]


def slug(text: str) -> str:
    """Filesystem-safe fragment: lowercase, alphanumerics and dashes only."""
    out = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return out or "unknown"


@dataclass(frozen=True)
class RunPaths:
    """Every path in a run folder. Nothing else may construct these strings."""

    root: Path
    run_id: str

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    # canonical tables
    @property
    def requests(self) -> Path:
        return self.root / "requests.parquet"

    @property
    def server_samples(self) -> Path:
        return self.root / "server_samples.parquet"

    @property
    def gpu_samples(self) -> Path:
        return self.root / "gpu_samples.parquet"

    @property
    def devices(self) -> Path:
        return self.root / "devices.parquet"

    @property
    def events(self) -> Path:
        return self.root / "events.parquet"

    # derived, regenerable from raw/ via `perf ingest --rebuild`
    @property
    def hist_windows(self) -> Path:
        return self.root / "hist_windows.parquet"

    @property
    def grid(self) -> Path:
        return self.root / "grid.parquet"

    @property
    def summary(self) -> Path:
        return self.root / "summary.json"

    # raw, append-only, never rewritten
    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def raw_metrics(self) -> Path:
        return self.raw / "metrics"

    @property
    def raw_gpu(self) -> Path:
        return self.raw / "gpu"

    @property
    def client_records(self) -> Path:
        return self.raw / "client_records.jsonl"

    @property
    def scrapes(self) -> Path:
        return self.raw / "scrapes.jsonl"

    @property
    def events_jsonl(self) -> Path:
        return self.raw / "events.jsonl"

    @property
    def bench_result(self) -> Path:
        return self.raw / "bench_result.json"

    def mkdirs(self) -> "RunPaths":
        for d in (self.root, self.raw, self.raw_metrics, self.raw_gpu):
            d.mkdir(parents=True, exist_ok=True)
        return self


def make_run_id(model: str, workload: str, shash: str, when: _dt.datetime | None = None) -> tuple[str, str]:
    """Return (date_dir, run_id). `when` must be timezone-aware UTC."""
    when = when or _dt.datetime.now(_dt.timezone.utc)
    date_dir = when.strftime("%Y-%m-%d")
    run_id = f"{when.strftime('%H-%M-%S')}_{slug(model)}_{slug(workload)}_{shash}"
    return date_dir, run_id


def run_paths(runs_root: Path, model: str, workload: str, spec: Any,
              when: _dt.datetime | None = None) -> RunPaths:
    shash = spec_hash(spec)
    date_dir, run_id = make_run_id(model, workload, shash, when)
    return RunPaths(root=Path(runs_root) / date_dir / run_id, run_id=run_id)
