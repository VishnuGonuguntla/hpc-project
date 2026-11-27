"""The static GPU peak table, loaded from ``config/gpus.toml``.

Peak bandwidth and dense FLOPS cannot be read from NVML, but MBU and MFU are
meaningless without them. An absent value stays ``None`` all the way through so
analysis says "unavailable" instead of printing a plausible wrong number.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config" / "gpus.toml"


@dataclass(frozen=True)
class Sku:
    key: str
    name: str
    match: tuple[str, ...]
    memory_gb: int | None = None
    memory_type: str | None = None
    peak_hbm_bw_gbps: float | None = None
    peak_flops_bf16: float | None = None       # DENSE
    peak_flops_fp8: float | None = None        # None where unsupported
    derived: bool = False
    supports_fp8: bool = False
    nvlink_bw_gbps: float | None = None
    nvlink_is_bridge_only: bool | None = None
    tdp_w: float | None = None
    max_tdp_w: float | None = None
    mig_capable: bool = False
    mig_max_instances: int | None = None
    arch: str | None = None


@lru_cache(maxsize=4)
def table(path: str | None = None) -> dict[str, Sku]:
    p = Path(path) if path else DEFAULT_PATH
    with open(p, "rb") as fh:
        raw = tomllib.load(fh)
    out = {}
    for key, data in raw.items():
        data = dict(data)
        data["match"] = tuple(data.get("match", ()))
        out[key] = Sku(key=key, **data)
    return out


def lookup(device_name: str, path: str | None = None) -> Sku | None:
    """Resolve an NVML device name to a SKU. Longest match wins."""
    if not device_name:
        return None
    best, best_len = None, -1
    for sku in table(path).values():
        for frag in sku.match:
            if frag.lower() in device_name.lower() and len(frag) > best_len:
                best, best_len = sku, len(frag)
    return best


def missing_peaks(sku: Sku | None) -> list[str]:
    """Which roofline inputs are absent, so callers can suppress those metrics."""
    if sku is None:
        return ["peak_hbm_bw_gbps", "peak_flops_bf16"]
    out = []
    if sku.peak_hbm_bw_gbps is None:
        out.append("peak_hbm_bw_gbps")
    if sku.peak_flops_bf16 is None:
        out.append("peak_flops_bf16")
    return out
