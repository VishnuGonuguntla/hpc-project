"""Orchestrate one measured run.

Phase order, and why: ``warmup -> drain -> measure -> drain -> cooldown``.
The drain barriers are the whole point. Diffing two *quiesced* ``/metrics``
snapshots makes the histogram bracket error zero, instead of "one scrape interval
of in-flight requests". A drain that times out marks the run invalid rather than
producing numbers that look fine.
"""
from __future__ import annotations

import asyncio
import datetime as _dt
import json
import platform
import socket
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Awaitable, Callable

import httpx

from perf import ids
from perf.collectors import registry as R
from perf.collectors.gpu_agent import GpuSampler, pick_backend
from perf.collectors.vllm_metrics import MetricsScraper
from perf.config import RunSpec
from perf.ingest import schema
from perf.ingest.histdiff import CounterResetError, HistogramInvariantError, diff, diff_counter
from perf.ingest.writer import write
from perf.load.async_client import LoadGenerator, WorkloadSpec
from perf.scheduler import periodic


def _git() -> dict:
    def run(*args):
        try:
            return subprocess.run(args, capture_output=True, text=True,
                                  timeout=5).stdout.strip() or None
        except Exception:                                   # noqa: BLE001
            return None
    return {"commit": run("git", "rev-parse", "HEAD"),
            "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain"))}


class Runner:
    def __init__(self, spec: RunSpec, runs_root: Path | str | None = None):
        self.spec = spec
        self.runs_root = Path(runs_root or spec.runs_root)
        self.paths = ids.run_paths(self.runs_root, spec.server.model,
                                   spec.workload.name, spec.hashable()).mkdirs()
        self.run_id = self.paths.run_id
        self.events: list[dict] = []
        self.warnings: list[str] = []
        self.invalid_reasons: list[str] = []
        self.manifest: dict = {}

    # --- events -------------------------------------------------------------
    def event(self, name: str, phase: str = "", **attrs) -> None:
        self.events.append({"run_id": self.run_id, "t_unix": time.time(),
                            "t_mono_ns": time.monotonic_ns(), "name": name,
                            "phase": phase, "attrs_json": json.dumps(attrs) if attrs else None})

    # --- main ---------------------------------------------------------------
    async def run(self, external: Callable[[], Awaitable[list[dict]]] | None = None) -> dict:
        """One measured run.

        ``external``: instead of our load generator, something else (a coding agent)
        sends the requests. It is awaited as the measure phase, between the two drain
        barriers, and returns that client's request rows (``schema.REQUESTS``). No
        warmup then: the run is that client's traffic and nothing else.
        """
        spec = self.spec
        t_run_start = time.time()
        self.event("run_start")

        workload = WorkloadSpec(
            n_requests=spec.workload.n_requests, concurrency=spec.workload.concurrency,
            request_rate=spec.workload.request_rate, input_len=spec.workload.input_len,
            output_len=spec.workload.output_len, input_len_jitter=spec.workload.input_len_jitter,
            shared_prefix_len=spec.workload.shared_prefix_len, seed=spec.workload.seed,
            model=spec.server.model)
        loadgen = LoadGenerator(spec.server.base_url, workload)

        gpu_rows: list[dict] = []
        devices: list[dict] = []
        gpu_stats = None

        async with MetricsScraper(spec.server.base_url, self.paths.raw_metrics,
                                  archive=spec.collect.enabled) as scraper:
            # fail now rather than produce blank columns later
            report = await scraper.check_contract()
            if report.optional_absent:
                self.warnings.append("optional metrics absent: "
                                     + ", ".join(report.optional_absent))
            self.event("metric_contract_ok", n_present=len(report.present))

            server_info = await self._probe_server(spec.server.base_url, scraper)

            stop = asyncio.Event()
            collectors: list[asyncio.Task] = []

            if spec.collect.enabled:
                scraper.phase = "warmup"
                collectors.append(asyncio.create_task(
                    periodic(spec.collect.metrics_interval_s,
                             lambda: scraper.scrape("periodic"), stop)))

                # the synthetic backend follows real batch occupancy, so the GPU
                # series correlates with load exactly as it would on a real node
                def load_signal() -> float:
                    last = scraper.scrapes[-1] if scraper.scrapes else None
                    if last is None:
                        return 0.0
                    running = last.gauge(R.NUM_RUNNING) or 0
                    return min(1.0, running / max(1, spec.server.max_num_seqs))

                backend = pick_backend(spec.collect.gpu_backend,
                                       n_synthetic=spec.collect.synthetic_gpus,
                                       load_fn=load_signal)
                sampler = GpuSampler(backend)
                devices = sampler.devices
                collectors.append(asyncio.create_task(
                    periodic(spec.collect.gpu_interval_s, sampler.sample, stop)))
            else:
                self.warnings.append("collectors disabled (--no-collect): "
                                     "observer-effect A/B run, no server or GPU series")
                sampler = backend = None

            try:
                # --- warmup -------------------------------------------------
                if external is None and spec.workload.warmup_requests:
                    self.event("warmup_start", "warmup")
                    await loadgen.run("warmup", spec.workload.warmup_requests)
                    self.event("warmup_end", "warmup")

                # --- barrier ------------------------------------------------
                scraper.phase = "barrier"
                drained, snap_before = await scraper.drain(spec.collect.drain_timeout_s)
                self.event("drain_complete", "barrier", drained=drained, which="pre")
                if not drained:
                    self.invalid_reasons.append("drain_timeout")

                # --- measure ------------------------------------------------
                scraper.phase = "measure"
                self.event("measure_start", "measure")
                t_measure_start = time.time()
                if external is None:
                    await loadgen.run("measure", spec.workload.n_requests)
                else:
                    external_rows = await external()
                t_measure_end = time.time()
                self.event("measure_end", "measure")

                # --- barrier ------------------------------------------------
                scraper.phase = "barrier"
                drained2, snap_after = await scraper.drain(spec.collect.drain_timeout_s)
                self.event("drain_complete", "barrier", drained=drained2, which="post")
                if not drained2:
                    self.invalid_reasons.append("drain_timeout")
            finally:
                stop.set()
                results = await asyncio.gather(*collectors, return_exceptions=True)
                if spec.collect.enabled and results:
                    gpu_stats = results[-1] if not isinstance(results[-1], Exception) else None
                if backend is not None:
                    backend.close()

            if sampler is not None:
                gpu_rows = sampler.rows

            server_info_end = await self._probe_server(spec.server.base_url, scraper)
            if (server_info.get("boot_token") and
                    server_info["boot_token"] != server_info_end.get("boot_token")):
                self.invalid_reasons.append("server_restarted")

            # --- histogram diffs ------------------------------------------
            hist_rows = self._diff_histograms(snap_before, snap_after)
            counters = self._diff_counters(snap_before, snap_after)
            server_rows = [r for sc in scraper.scrapes for r in sc.rows(self.run_id)]
            scrape_health = scraper.interval_summary()

        # --- write ---------------------------------------------------------
        if external is None:
            request_rows = [r.to_row(self.run_id) for r in loadgen.records]
        else:
            request_rows = [{**row, "run_id": self.run_id} for row in external_rows]
        measured_rows = [r for r in request_rows if r["phase"] == "measure"]

        write(self.paths.requests, request_rows, schema.REQUESTS)
        write(self.paths.server_samples, server_rows, schema.SERVER_SAMPLES)
        write(self.paths.gpu_samples,
              [self._gpu_row(r) for r in gpu_rows], schema.GPU_SAMPLES)
        write(self.paths.devices, self._device_rows(devices), schema.DEVICES)
        write(self.paths.events, self.events, schema.EVENTS)
        write(self.paths.hist_windows,
              [{"run_id": self.run_id, "phase": "measure", **row} for row in hist_rows],
              schema.HIST_WINDOWS)

        with self.paths.client_records.open("w") as fh:
            for row in request_rows:
                fh.write(json.dumps(row) + "\n")

        self.manifest = {
            "run_id": self.run_id,
            "spec_hash": ids.spec_hash(self.spec.hashable()),
            "created_utc": _dt.datetime.fromtimestamp(t_run_start, _dt.timezone.utc).isoformat(),
            "status": "invalid" if self.invalid_reasons else "ok",
            "invalid_reasons": self.invalid_reasons,
            "warnings": self.warnings,
            "resolved_spec": asdict(self.spec),
            "server": server_info | {"at_end": server_info_end},
            "harness": {
                "git": _git(),
                "host": {"hostname": socket.gethostname(),
                         "platform": platform.platform(),
                         "python": platform.python_version()},
            },
            "gpu": {"backend": devices and devices[0].get("driver_version"),
                    "n_devices": len(devices),
                    "sampling": gpu_stats.summary() if gpu_stats else None},
            "collectors": {"scrape": scrape_health,
                           "metrics_interval_s": self.spec.collect.metrics_interval_s,
                           "gpu_interval_s": self.spec.collect.gpu_interval_s},
            "counters": counters,
            "timing": {"t_run_start": t_run_start,
                       "t_measure_start": t_measure_start, "t_measure_end": t_measure_end,
                       "measure_duration_s": t_measure_end - t_measure_start,
                       "t_run_end": time.time()},
            "counts": {"requests_total": len(request_rows),
                       "requests_measured": len(measured_rows),
                       "requests_ok": sum(1 for r in measured_rows if r["success"]),
                       "server_samples": len(server_rows),
                       "gpu_samples": len(gpu_rows)},
            "histograms": {"le_set_hashes": {r["metric"]: r["le_set_hash"] for r in hist_rows}},
        }
        self.paths.manifest.write_text(json.dumps(self.manifest, indent=2, default=str))
        return self.manifest

    # --- helpers ------------------------------------------------------------
    async def _probe_server(self, base_url: str, scraper: MetricsScraper) -> dict:
        info: dict = {}
        try:
            async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as c:
                info["version"] = (await c.get("/version")).json()
        except Exception as exc:                            # noqa: BLE001
            info["version_error"] = repr(exc)
        cfg = [s for s in (scraper.scrapes[-1].samples if scraper.scrapes else [])
               if s.name == R.CACHE_CONFIG_INFO]
        if cfg:
            info["cache_config_info"] = cfg[0].labels
            info["boot_token"] = cfg[0].labels.get("num_gpu_blocks")
        return info

    def _diff_histograms(self, before, after) -> list[dict]:
        rows = []
        for metric in R.DIFFED_HISTOGRAMS:
            b, a = before.buckets(metric), after.buckets(metric)
            if not b or not a:
                continue
            bs, bc = before.hist_sum_count(metric)
            as_, ac = after.hist_sum_count(metric)
            if None in (bs, bc, as_, ac):
                continue
            try:
                rows.append(diff(metric, b, a, bs, as_, bc, ac).to_row())
            except CounterResetError as exc:
                self.invalid_reasons.append("counter_reset")
                self.warnings.append(f"counter reset on {metric}: {exc}")
            except HistogramInvariantError as exc:
                self.invalid_reasons.append("histogram_invariant")
                self.warnings.append(f"histogram invariant on {metric}: {exc}")
        return rows

    def _diff_counters(self, before, after) -> dict:
        out: dict = {}
        for name in (R.PROMPT_TOKENS, R.GENERATION_TOKENS, R.REQUEST_SUCCESS,
                     R.PREFIX_CACHE_QUERIES, R.PREFIX_CACHE_HITS, R.ADMISSION_REJECTIONS):
            try:
                out[name] = diff_counter(name, before.counter_sum(name), after.counter_sum(name))
            except CounterResetError as exc:
                self.invalid_reasons.append("counter_reset")
                self.warnings.append(str(exc))
        q, h = out.get(R.PREFIX_CACHE_QUERIES), out.get(R.PREFIX_CACHE_HITS)
        # delta-based, never the ratio of raw cumulative values
        out["prefix_cache_hit_rate"] = (h / q) if (q and h is not None) else None
        return out

    def _gpu_row(self, row: dict) -> dict:
        keep = set(schema.GPU_SAMPLES.names)
        out = {k: v for k, v in row.items() if k in keep}
        out["run_id"] = self.run_id
        out["t_unix"] = row.get("t_unix_node")      # no skew correction for a local node
        mask = row.get("throttle_mask") or 0
        out["thr_sw_power"] = bool(mask & 0x4)
        out["thr_hw_slowdown"] = bool(mask & 0x8)
        out["thr_thermal"] = bool(mask & 0x40)
        return out

    def _device_rows(self, devices: list[dict]) -> list[dict]:
        from perf.gpus import lookup
        rows = []
        for d in devices:
            sku = lookup(d.get("gpu_name", ""))
            rows.append({
                "run_id": self.run_id, "node": socket.gethostname(),
                "gpu_uuid": d.get("gpu_uuid"), "gpu_index": d.get("gpu_index"),
                "gpu_name": d.get("gpu_name"), "sku_key": sku.key if sku else None,
                "pci_bus_id": d.get("pci_bus_id"),
                "mem_total_bytes": d.get("mem_total_bytes"),
                "driver_version": d.get("driver_version"),
                "cuda_version": None,
                "server_id": self.spec.server.name,
                "owned_by_server": True,
                "tp_rank": d.get("gpu_index"), "pp_rank": 0, "rank_inferred": True,
                "attribution_method": "config_only",
                "exclusive": True,
                "peak_hbm_bw_gbps": sku.peak_hbm_bw_gbps if sku else None,
                "peak_flops_bf16": sku.peak_flops_bf16 if sku else None,
                "peak_flops_fp8": sku.peak_flops_fp8 if sku else None,
                "supports_fp8": sku.supports_fp8 if sku else None,
                "mig_mode": d.get("mig_mode"), "mig_instances": None,
                "nvlink_bw_gbps": sku.nvlink_bw_gbps if sku else None,
                "nvlink_is_bridge_only": sku.nvlink_is_bridge_only if sku else None,
                "topo_matrix": None,
                "power_limit_w": d.get("power_limit_w"),
                "max_power_limit_w": d.get("max_power_limit_w"),
                "max_sm_clock_mhz": d.get("max_sm_clock_mhz"),
                "sm_clock_locked": None,
            })
        return rows


async def run_once(spec: RunSpec, runs_root: Path | str | None = None) -> dict:
    return await Runner(spec, runs_root).run()
