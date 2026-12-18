"""Open a run folder for analysis."""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from perf.analysis import align, derive


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pq.read_table(path).to_pandas()


class Run:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        if not (self.root / "manifest.json").exists():
            raise FileNotFoundError(f"{self.root} is not a run folder (no manifest.json)")

    @cached_property
    def manifest(self) -> dict:
        return json.loads((self.root / "manifest.json").read_text())

    @property
    def run_id(self) -> str:
        return self.manifest["run_id"]

    @cached_property
    def requests(self) -> pd.DataFrame:
        return _read(self.root / "requests.parquet")

    @cached_property
    def server(self) -> pd.DataFrame:
        return _read(self.root / "server_samples.parquet")

    @cached_property
    def gpu(self) -> pd.DataFrame:
        return _read(self.root / "gpu_samples.parquet")

    @cached_property
    def devices(self) -> pd.DataFrame:
        return _read(self.root / "devices.parquet")

    @cached_property
    def hist_windows(self) -> pd.DataFrame:
        return _read(self.root / "hist_windows.parquet")

    @cached_property
    def events(self) -> pd.DataFrame:
        return _read(self.root / "events.parquet")

    @cached_property
    def server_wide(self) -> pd.DataFrame:
        return align.server_wide(self.server)

    @cached_property
    def grid(self) -> pd.DataFrame:
        t = self.manifest.get("timing", {}) or {}
        window = None
        if t.get("t_measure_start") and t.get("t_measure_end"):
            window = (float(t["t_measure_start"]), float(t["t_measure_end"]))
        return align.to_grid(self.requests, self.server, self.gpu, self.run_id,
                             measure_window=window)

    def requests_with_server_state(self, tolerance_s: float | None = None) -> pd.DataFrame:
        """Each request stamped with the server state it entered."""
        tol = tolerance_s or (self.manifest.get("collectors", {})
                              .get("metrics_interval_s", 0.25) / 2)
        return align.asof_attach(self.requests, self.server_wide, tol)

    def derived(self) -> derive.Derived:
        return derive.all_metrics(self.requests, self.server, self.gpu,
                                  self.devices, self.grid, self.manifest,
                                  server_wide=self.server_wide,
                                  hist_windows=self.hist_windows)

    def summary(self, force: bool = False) -> dict:
        """Run-level numbers, or a refusal.

        An invalid run (a counter reset, a drain timeout, a server restart mid-run)
        gets **no run-level metrics**. The numbers would look entirely plausible,
        which is exactly why they must not be printed. ``force=True`` is available
        for debugging and labels the output accordingly.
        """
        invalid = self.manifest.get("invalid_reasons", []) or []
        base = {
            "run_id": self.run_id,
            "status": self.manifest.get("status"),
            "invalid_reasons": invalid,
            "warnings": self.manifest.get("warnings", []),
            "spec_hash": self.manifest.get("spec_hash"),
            "le_set_hashes": self.manifest.get("histograms", {}).get("le_set_hashes", {}),
        }
        if invalid and not force:
            return base | {
                "metrics": {}, "unavailable": {},
                "metrics_suppressed": (
                    "this run is invalid (" + ", ".join(invalid) + "), so no run-level "
                    "numbers are reported; re-run, or pass force=True to inspect them"),
            }
        out = base | self.derived().as_dict()
        if invalid:
            out["forced"] = True
        return out

    def write_derived(self) -> None:
        """Persist the derived tables. Regenerable, so safe to overwrite."""
        from perf.ingest import schema
        from perf.ingest.writer import write
        grid = self.grid
        if not grid.empty:
            write(self.root / "grid.parquet",
                  grid.to_dict("records"), schema.GRID)
        # grid.parquet is still written for an invalid run: the raw timeline is
        # what you need in order to see *why* it failed.
        (self.root / "summary.json").write_text(json.dumps(self.summary(), indent=2, default=str))

    def kv_pressure_curve(self, bins: int = 10) -> pd.DataFrame:
        """TTFT percentiles binned by KV utilization at send time: the saturation knee."""
        df = self.requests_with_server_state()
        col = "kv_cache_usage_at_send"
        if col not in df or df[col].isna().all():
            return pd.DataFrame()
        sub = df[df.success & df[col].notna()].copy()
        if sub.empty:
            return pd.DataFrame()
        sub["kv_decile"] = pd.cut(sub[col], bins=bins)
        out = (sub.groupby("kv_decile", observed=True)
                  .agg(n=("ttft_s", "size"),
                       ttft_p50=("ttft_s", lambda s: s.quantile(0.5)),
                       ttft_p95=("ttft_s", lambda s: s.quantile(0.95)),
                       queue_mean=("num_requests_waiting_at_send", "mean"))
                  .reset_index())
        return out


def find_runs(runs_root: Path | str = "runs") -> list[Path]:
    return sorted(p.parent for p in Path(runs_root).glob("*/*/manifest.json"))


def open_run(path: Path | str | None = None, runs_root: Path | str = "runs") -> Run:
    """Open a run folder, defaulting to the most recent one."""
    if path:
        return Run(path)
    runs = find_runs(runs_root)
    if not runs:
        raise FileNotFoundError(f"no runs under {runs_root}")
    return Run(runs[-1])
