"""TOML profiles -> frozen dataclasses.

Profiles mirror the ``void-agents`` layout on the ``pipeline`` branch:
``config/models/*.toml``, ``config/clusters/*.toml``, ``config/workloads/*.toml``.
The resolved spec is what gets hashed into ``spec_hash``, so anything that
changes a measurement must live in here, and anything that does not must not.
"""
from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ServerSpec:
    name: str = "mock"
    base_url: str = "http://127.0.0.1:8100"
    model: str = "mock/Qwen3-8B"
    launch: list[str] = field(default_factory=list)   # argv; empty = already running
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    dtype: str = "bfloat16"
    quantization: str | None = None
    max_num_seqs: int = 256
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.90
    enable_prefix_caching: bool = True
    kv_cache_metrics_sample: bool = False             # perturbs what it measures


@dataclass(frozen=True)
class WorkloadProfile:
    name: str = "smoke"
    n_requests: int = 64
    warmup_requests: int = 8
    concurrency: int = 8
    request_rate: float | None = None
    input_len: int = 256
    output_len: int = 32
    input_len_jitter: float = 0.0
    shared_prefix_len: int = 0
    seed: int = 1234


@dataclass(frozen=True)
class CollectSpec:
    metrics_interval_s: float = 0.25     # vLLM updates these per engine step
    gpu_interval_s: float = 0.10         # floor where DCGM PROF fields stay in one group
    gpu_backend: str = "auto"            # auto|nvml|dcgm|synthetic
    synthetic_gpus: int = 2
    enabled: bool = True                 # --no-collect for the observer-effect A/B
    drain_timeout_s: float = 60.0


@dataclass(frozen=True)
class SloSpec:
    ttft_p95_s: float = 0.5
    tpot_p95_s: float = 0.05
    usd_per_gpu_hour: float = 0.0        # 0 = cost metrics suppressed


@dataclass(frozen=True)
class RunSpec:
    server: ServerSpec = field(default_factory=ServerSpec)
    workload: WorkloadProfile = field(default_factory=WorkloadProfile)
    collect: CollectSpec = field(default_factory=CollectSpec)
    slo: SloSpec = field(default_factory=SloSpec)
    runs_root: str = "runs"

    def hashable(self) -> dict[str, Any]:
        """What identifies this measurement.

        ``base_url``, ``runs_root`` and the collector intervals are excluded: where
        the server happens to listen does not change the experiment. ``enabled``
        *is* included, because collecting or not collecting changes the result.
        """
        d = asdict(self)
        d["server"].pop("base_url", None)
        d["server"].pop("launch", None)
        d.pop("runs_root", None)
        d["collect"] = {"enabled": self.collect.enabled,
                        "gpu_backend": self.collect.gpu_backend}
        return d


def _load_toml(path: Path) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def _filter(cls, data: dict) -> dict:
    allowed = {f.name for f in cls.__dataclass_fields__.values()}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown key(s) {sorted(unknown)}")
    return {k: v for k, v in data.items() if k in allowed}


def load(config_dir: Path | str = "config", *, model: str | None = None,
         workload: str | None = None, overrides: dict | None = None) -> RunSpec:
    """Compose a RunSpec from named profiles plus explicit overrides."""
    root = Path(config_dir)
    server = ServerSpec()
    workload_profile = WorkloadProfile()

    if model:
        data = _load_toml(root / "models" / f"{model}.toml")
        server = ServerSpec(**_filter(ServerSpec, {"name": model, **data}))
    if workload:
        data = _load_toml(root / "workloads" / f"{workload}.toml")
        workload_profile = WorkloadProfile(**_filter(WorkloadProfile, {"name": workload, **data}))

    spec = RunSpec(server=server, workload=workload_profile)
    for key, value in (overrides or {}).items():
        if "." in key:
            section, attr = key.split(".", 1)
            sub = getattr(spec, section)
            spec = _replace(spec, section, _replace(sub, attr, value))
        else:
            spec = _replace(spec, key, value)
    return spec


def _replace(obj, attr: str, value):
    import dataclasses
    if not hasattr(obj, attr):
        raise ValueError(f"{type(obj).__name__} has no field {attr!r}")
    return dataclasses.replace(obj, **{attr: value})
