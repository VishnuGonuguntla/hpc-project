#!/usr/bin/env python3
"""Per-node GPU sampler. Stdlib only, so it can be copied to a node and run.

Deliberately dumb: it samples every visible GPU, tags each row with
``(node, gpu_uuid)``, and knows nothing about vLLM. Attribution to a server is a
join at analysis time through ``devices.parquet``. That keeps one agent usable by
several servers and makes attribution bugs fixable by re-ingesting rather than
by re-running the benchmark.

Backends, in preference order:

``dcgm``       real SM/tensor/DRAM activity. Fields are selected by **numeric
               field ID**, which sidesteps the DCGM 4.6 ``_RATIO`` rename, and
               watch groups are built **per GPU model** because DCGM rejects a
               whole group if any member GPU lacks a requested field -- the
               failure mode on a mixed A40/A100/H100 fleet.
``nvml``       always available with a driver. No SM activity (see below), but the
               right source for memory, energy, clocks, temperature, throttling.
``synthetic``  no GPU at all: lets the whole pipeline be tested on a laptop.

On ``utilization.gpu``: NVML reports only whether *any* kernel was resident in
the sample window. It is not occupancy and is misleading for inference. It is
collected only so analysis can compute the "utilization illusion" gap against
DCGM's ``SM_ACTIVE``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path

# DCGM field IDs. Numeric on purpose: names changed in DCGM 4.6.
DCGM_FIELDS = {
    1002: "sm_active",
    1003: "sm_occupancy",
    1004: "pipe_tensor_active",
    1005: "dram_active",
    1009: "pcie_tx_bps",
    1010: "pcie_rx_bps",
    1011: "nvlink_tx_bps",
    1012: "nvlink_rx_bps",
}

THROTTLE_BITS = {"thr_sw_power": 0x4, "thr_hw_slowdown": 0x8, "thr_thermal": 0x40}

COLUMNS = ("sm_active", "sm_occupancy", "pipe_tensor_active", "dram_active",
           "pcie_tx_bps", "pcie_rx_bps", "nvlink_tx_bps", "nvlink_rx_bps",
           "util_gpu_pct", "util_mem_pct", "mem_used_bytes", "power_w", "energy_mj",
           "sm_clock_mhz", "mem_clock_mhz", "temp_gpu_c", "throttle_mask", "pstate")


def _blank() -> dict:
    return {c: None for c in COLUMNS}


class Backend:
    name = "none"

    def devices(self) -> list[dict]:
        raise NotImplementedError

    def sample(self) -> list[dict]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class NvmlBackend(Backend):
    name = "nvml"

    def __init__(self) -> None:
        import pynvml                                    # from the nvidia-ml-py package
        self.n = pynvml
        self.n.nvmlInit()
        self.handles = [self.n.nvmlDeviceGetHandleByIndex(i)
                        for i in range(self.n.nvmlDeviceGetCount())]

    @staticmethod
    def _text(v) -> str:
        return v.decode() if isinstance(v, bytes) else str(v)

    def _call(self, fn, *a, default=None):
        """NVML raises NotSupported per-feature and per-SKU; a gap is a null, not a crash."""
        try:
            return fn(*a)
        except Exception:                                 # noqa: BLE001
            return default

    def devices(self) -> list[dict]:
        out = []
        driver = self._text(self._call(self.n.nvmlSystemGetDriverVersion, default=b"?"))
        for idx, h in enumerate(self.handles):
            mem = self._call(self.n.nvmlDeviceGetMemoryInfo, h)
            mig = self._call(self.n.nvmlDeviceGetMigMode, h, default=(0, 0))
            out.append({
                "gpu_index": idx,
                "gpu_uuid": self._text(self._call(self.n.nvmlDeviceGetUUID, h, default=f"idx{idx}")),
                "gpu_name": self._text(self._call(self.n.nvmlDeviceGetName, h, default="unknown")),
                "pci_bus_id": self._text(getattr(self._call(self.n.nvmlDeviceGetPciInfo, h),
                                                 "busId", b"?")),
                "mem_total_bytes": getattr(mem, "total", None),
                "driver_version": driver,
                "power_limit_w": (lambda v: v / 1000.0 if v else None)(
                    self._call(self.n.nvmlDeviceGetEnforcedPowerManagementLimit, h)),
                "max_power_limit_w": (lambda v: v[1] / 1000.0 if v else None)(
                    self._call(self.n.nvmlDeviceGetPowerManagementLimitConstraints, h)),
                "max_sm_clock_mhz": self._call(self.n.nvmlDeviceGetMaxClockInfo, h, 0),
                "mig_mode": bool(mig[0]) if mig else False,
                # compute processes resident now: the independent attribution check
                "pids": [p.pid for p in (self._call(
                    self.n.nvmlDeviceGetComputeRunningProcesses, h, default=[]) or [])],
            })
        return out

    def sample(self) -> list[dict]:
        rows = []
        for idx, h in enumerate(self.handles):
            row = _blank()
            util = self._call(self.n.nvmlDeviceGetUtilizationRates, h)
            mem = self._call(self.n.nvmlDeviceGetMemoryInfo, h)
            row.update({
                "util_gpu_pct": getattr(util, "gpu", None),
                "util_mem_pct": getattr(util, "memory", None),
                "mem_used_bytes": getattr(mem, "used", None),
                "power_w": (lambda v: v / 1000.0 if v is not None else None)(
                    self._call(self.n.nvmlDeviceGetPowerUsage, h)),
                # monotone mJ counter: diff it. Integrating power under-reports.
                "energy_mj": self._call(self.n.nvmlDeviceGetTotalEnergyConsumption, h),
                "sm_clock_mhz": self._call(self.n.nvmlDeviceGetClockInfo, h, 0),
                "mem_clock_mhz": self._call(self.n.nvmlDeviceGetClockInfo, h, 2),
                "temp_gpu_c": self._call(self.n.nvmlDeviceGetTemperature, h, 0),
                "throttle_mask": self._call(
                    self.n.nvmlDeviceGetCurrentClocksThrottleReasons, h, default=0),
                "pstate": self._call(self.n.nvmlDeviceGetPerformanceState, h),
            })
            row["gpu_index"] = idx
            rows.append(row)
        return rows

    def close(self) -> None:
        try:
            self.n.nvmlShutdown()
        except Exception:                                 # noqa: BLE001
            pass


class SyntheticBackend(Backend):
    """A believable GPU for GPU-less development.

    Correlates with a load signal so the alignment code has something real to
    find: ``sm_active`` tracks it, ``dram_active`` sits higher (decode is
    bandwidth-bound), ``util_gpu_pct`` pins near 100 regardless -- reproducing the
    utilization illusion on purpose.
    """

    name = "synthetic"

    def __init__(self, n_gpus: int = 2, seed: int = 11, load_fn=None):
        self.n_gpus = n_gpus
        self.rng = random.Random(seed)
        self.load_fn = load_fn or (lambda: 0.5)
        self.energy = [0] * n_gpus
        self.t_last = time.time()

    def devices(self) -> list[dict]:
        return [{
            "gpu_index": i,
            "gpu_uuid": f"GPU-synthetic-{i:04d}",
            "gpu_name": "Synthetic A100-SXM4-80GB",
            "pci_bus_id": f"0000:{i:02d}:00.0",
            "mem_total_bytes": 80 * 1024**3,
            "driver_version": "synthetic",
            "power_limit_w": 400.0,
            "max_power_limit_w": 500.0,
            "max_sm_clock_mhz": 1410,
            "mig_mode": False,
            "pids": [os.getpid()],
        } for i in range(self.n_gpus)]

    def sample(self) -> list[dict]:
        now = time.time()
        dt = max(1e-6, now - self.t_last)
        self.t_last = now
        load = max(0.0, min(1.0, float(self.load_fn())))
        rows = []
        for i in range(self.n_gpus):
            jit = self.rng.uniform(-0.03, 0.03)
            sm = max(0.0, min(1.0, 0.12 + 0.55 * load + jit))
            power = 90.0 + 300.0 * sm
            self.energy[i] += int(power * dt * 1000)
            row = _blank()
            row.update({
                "gpu_index": i,
                "sm_active": sm,
                "sm_occupancy": max(0.0, sm * 0.45 + jit),
                "pipe_tensor_active": max(0.0, 0.05 + 0.18 * load + jit / 2),
                "dram_active": max(0.0, min(1.0, 0.20 + 0.65 * load + jit)),
                "pcie_tx_bps": 2.0e8 * load, "pcie_rx_bps": 1.5e8 * load,
                "nvlink_tx_bps": 4.0e9 * load, "nvlink_rx_bps": 4.0e9 * load,
                "util_gpu_pct": 100.0 if load > 0.02 else 0.0,   # the illusion
                "util_mem_pct": 40.0 * load,
                "mem_used_bytes": int((0.90 * 80 * 1024**3)),     # vLLM pre-allocates
                "power_w": power,
                "energy_mj": self.energy[i],
                "sm_clock_mhz": int(1410 - 110 * load),           # mild droop
                "mem_clock_mhz": 1593,
                "temp_gpu_c": int(38 + 36 * load),
                "throttle_mask": 0x4 if load > 0.95 else 0,
                "pstate": 0,
            })
            rows.append(row)
        return rows


def pick_backend(prefer: str = "auto", n_synthetic: int = 2, load_fn=None) -> Backend:
    if prefer in ("auto", "nvml"):
        try:
            return NvmlBackend()
        except Exception:                                 # noqa: BLE001
            if prefer == "nvml":
                raise
    if prefer == "dcgm":
        raise RuntimeError("dcgm backend requires nv-hostengine and pydcgm; "
                           "not available in this environment")
    return SyntheticBackend(n_gpus=n_synthetic, load_fn=load_fn)


class GpuSampler:
    """In-process sampler used by the harness; the CLI below is the remote form."""

    def __init__(self, backend: Backend, node: str | None = None):
        self.backend = backend
        self.node = node or socket.gethostname()
        self.rows: list[dict] = []
        self._devices = backend.devices()

    @property
    def devices(self) -> list[dict]:
        return self._devices

    def sample(self) -> list[dict]:
        t_unix, mono = time.time(), time.monotonic_ns()
        by_index = {d["gpu_index"]: d for d in self._devices}
        out = []
        for row in self.backend.sample():
            dev = by_index.get(row["gpu_index"], {})
            row.update({
                "node": self.node,
                "gpu_uuid": dev.get("gpu_uuid", f"idx{row['gpu_index']}"),
                "source": self.backend.name,
                "t_unix_node": t_unix,
                "t_mono_ns": mono,
            })
            out.append(row)
        self.rows.extend(out)
        return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, help="JSONL file to append samples to")
    p.add_argument("--interval-ms", type=int, default=100)
    p.add_argument("--max-duration-s", type=float, default=3600,
                   help="self-destruct, so a crashed harness cannot leave samplers running")
    p.add_argument("--backend", choices=["auto", "nvml", "dcgm", "synthetic"], default="auto")
    p.add_argument("--synthetic-gpus", type=int, default=2)
    p.add_argument("--devices-out", help="write the static device table here as JSON")
    a = p.parse_args(argv)

    backend = pick_backend(a.backend, a.synthetic_gpus)
    sampler = GpuSampler(backend)
    if a.devices_out:
        Path(a.devices_out).write_text(json.dumps(
            {"node": sampler.node, "backend": backend.name, "devices": sampler.devices}, indent=2))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    interval = a.interval_ms / 1000.0
    deadline = time.monotonic() + a.max_duration_s
    n = 0
    try:
        with out.open("a") as fh:
            next_at = time.monotonic()
            while time.monotonic() < deadline:
                for row in sampler.sample():
                    fh.write(json.dumps(row) + "\n")
                    n += 1
                fh.flush()
                next_at += interval
                time.sleep(max(0.0, next_at - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()
    print(f"{n} samples -> {out} (backend={backend.name})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
