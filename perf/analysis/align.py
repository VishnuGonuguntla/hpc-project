"""Put three time bases onto one analyzable timeline.

Positions use ``t_unix``; durations always come from the monotonic clock of the
host that measured them. Three mechanisms, and the canonical tables are never
resampled:

``asof_attach``   stamp each request with the server state it *entered*.
``window_agg``    aggregate GPU columns over each request's lifetime.
``to_grid``       the 1 s timeline notebooks actually plot.

Note the deliberate asymmetry: GPU samples are never joined directly onto server
samples. Both go onto the grid instead, so neither inherits the other's jitter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from perf.collectors import registry as R

GAUGES = {
    R.NUM_RUNNING: "num_requests_running",
    R.NUM_WAITING: "num_requests_waiting",
    R.KV_CACHE_USAGE: "kv_cache_usage",
}
COUNTERS = {
    R.PROMPT_TOKENS: "prompt_tokens",
    R.GENERATION_TOKENS: "generation_tokens",
    R.PREFIX_CACHE_QUERIES: "prefix_cache_queries",
    R.PREFIX_CACHE_HITS: "prefix_cache_hits",
}


def server_wide(server: pd.DataFrame) -> pd.DataFrame:
    """Pivot the long server table into the handful of series worth plotting."""
    if server.empty or "metric" not in server.columns:
        return pd.DataFrame(columns=["t_unix"])
    wanted = set(GAUGES) | set(COUNTERS)
    sub = server[server.metric.isin(wanted)]
    if sub.empty:
        return pd.DataFrame(columns=["t_unix"])
    agg = (sub.groupby(["t_unix", "scrape_seq", "metric"], as_index=False)["value"]
              .sum())
    wide = agg.pivot_table(index=["t_unix", "scrape_seq"], columns="metric",
                           values="value", aggfunc="sum").reset_index()
    wide = wide.rename(columns={**GAUGES, **COUNTERS})
    return wide.sort_values("t_unix").reset_index(drop=True)


def asof_attach(requests: pd.DataFrame, wide: pd.DataFrame,
                tolerance_s: float, columns: list[str] | None = None) -> pd.DataFrame:
    """Attach server state at each request's send time.

    ``direction="nearest"`` with a tolerance: out of tolerance becomes null rather
    than a forward-fill across a collection gap, which would invent data.
    """
    if wide.empty or requests.empty:
        return requests
    cols = [c for c in (columns or list(GAUGES.values())) if c in wide.columns]
    if not cols:
        return requests
    left = requests.sort_values("t_send_unix")
    right = wide[["t_unix"] + cols].sort_values("t_unix")
    merged = pd.merge_asof(left, right, left_on="t_send_unix", right_on="t_unix",
                           direction="nearest", tolerance=tolerance_s)
    return merged.rename(columns={c: f"{c}_at_send" for c in cols}).drop(columns=["t_unix"])


def window_agg(requests: pd.DataFrame, gpu: pd.DataFrame, column: str,
               how: str = "mean") -> pd.Series:
    """Aggregate a GPU column over each request's ``[t_send, t_last_token]``.

    Vectorized with ``searchsorted``; no Python loop over requests.

    Caveat worth repeating wherever this is used: under high concurrency a
    request's window overlaps dozens of others, so this is *co-occurrence*, not
    causation.
    """
    if gpu.empty or requests.empty or column not in gpu.columns:
        return pd.Series(np.nan, index=requests.index)
    g = gpu.dropna(subset=["t_unix", column]).sort_values("t_unix")
    if g.empty:
        return pd.Series(np.nan, index=requests.index)
    times = g["t_unix"].to_numpy()
    vals = g[column].to_numpy(dtype=float)
    # mean over several GPUs at the same instant, so one timestamp -> one value
    uniq, inverse = np.unique(times, return_inverse=True)
    sums = np.bincount(inverse, weights=vals, minlength=uniq.size)
    counts = np.bincount(inverse, minlength=uniq.size)
    per_t = sums / np.maximum(counts, 1)
    csum = np.concatenate([[0.0], np.cumsum(per_t)])
    cmax = np.maximum.accumulate(np.concatenate([[-np.inf], per_t]))

    lo = np.searchsorted(uniq, requests["t_send_unix"].to_numpy(), side="left")
    hi = np.searchsorted(uniq, requests["t_last_token_unix"].fillna(
        requests["t_send_unix"]).to_numpy(), side="right")
    hi = np.maximum(hi, lo)
    n = hi - lo
    if how == "mean":
        out = np.where(n > 0, (csum[hi] - csum[lo]) / np.maximum(n, 1), np.nan)
    elif how == "max":
        out = np.array([per_t[a:b].max() if b > a else np.nan for a, b in zip(lo, hi)])
    else:
        raise ValueError(f"unsupported how={how!r}")
    return pd.Series(out, index=requests.index)


def achieved_concurrency(requests: pd.DataFrame, edges: np.ndarray) -> np.ndarray:
    """Mean in-flight request count per bin, from client-side interval overlap."""
    if requests.empty:
        return np.zeros(len(edges) - 1)
    starts = requests["t_send_unix"].to_numpy(dtype=float)
    ends = requests["t_last_token_unix"].fillna(requests["t_send_unix"]).to_numpy(dtype=float)
    out = np.zeros(len(edges) - 1)
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        overlap = np.minimum(ends, b) - np.maximum(starts, a)
        out[i] = np.clip(overlap, 0, None).sum() / (b - a)
    return out


def to_grid(requests: pd.DataFrame, server: pd.DataFrame, gpu: pd.DataFrame,
            run_id: str, bin_s: float = 1.0,
            measure_window: tuple[float, float] | None = None) -> pd.DataFrame:
    """Build the 1 s unified timeline.

    ``measure_window`` tags each bin's ``phase``, so analysis can exclude warmup
    and the drain barriers. Without it every bin is unphased, and any mean over
    the grid silently includes idle time.
    """
    wide = server_wide(server)
    sources = [s["t_unix"].dropna() for s in (wide, gpu) if not s.empty and "t_unix" in s]
    if not requests.empty and "t_send_unix" in requests.columns:
        sources.append(requests["t_send_unix"].dropna())
    sources = [s for s in sources if len(s)]
    if not sources:
        return pd.DataFrame()
    t0 = min(float(s.min()) for s in sources if len(s))
    t1 = max(float(s.max()) for s in sources if len(s))
    edges = np.arange(t0, t1 + bin_s, bin_s)
    if len(edges) < 2:
        edges = np.array([t0, t0 + bin_s])
    rows: list[dict] = []

    gpu_ok = not gpu.empty and "t_unix" in gpu
    has_requests = not requests.empty and "t_send_unix" in requests.columns
    conc = achieved_concurrency(requests, edges) if has_requests else np.zeros(len(edges) - 1)

    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        pannotationshase = None
        if measure_window is not None:
            m0, m1 = measure_window
            phase = "measure" if (a >= m0 - bin_s / 2 and a < m1) else "other"
        row: dict = {"run_id": run_id, "t_unix": float(a), "phase": phase}

        if not wide.empty:
            win = wide[(wide.t_unix >= a) & (wide.t_unix < b)]
            prev = wide[wide.t_unix < a]
            for metric, name in COUNTERS.items():
                if name not in wide.columns or win.empty:
                    continue
                first = (prev[name].iloc[-1] if not prev.empty
                         else win[name].iloc[0])
                delta = float(win[name].iloc[-1]) - float(first)
                key = {"prompt_tokens": "prompt_tokens_per_s",
                       "generation_tokens": "generation_tokens_per_s"}.get(name)
                if key:
                    row[key] = max(0.0, delta) / (b - a)
            if {"prefix_cache_hits", "prefix_cache_queries"} <= set(wide.columns) and not win.empty:
                pq_ = prev["prefix_cache_queries"].iloc[-1] if not prev.empty else win["prefix_cache_queries"].iloc[0]
                ph_ = prev["prefix_cache_hits"].iloc[-1] if not prev.empty else win["prefix_cache_hits"].iloc[0]
                dq = float(win["prefix_cache_queries"].iloc[-1]) - float(pq_)
                dh = float(win["prefix_cache_hits"].iloc[-1]) - float(ph_)
                row["prefix_cache_hit_rate"] = (dh / dq) if dq > 0 else None
            for name, key in (("num_requests_running", "num_requests_running_mean"),
                              ("num_requests_waiting", "num_requests_waiting_mean"),
                              ("kv_cache_usage", "kv_cache_usage_mean")):
                if name in wide.columns and not win.empty:
                    row[key] = float(win[name].mean())
            if "kv_cache_usage" in wide.columns and not win.empty:
                row["kv_cache_usage_p95"] = float(win["kv_cache_usage"].quantile(0.95))

        row["achieved_concurrency"] = float(conc[i])
        if has_requests:
            row["requests_sent"] = int(((requests.t_send_unix >= a) & (requests.t_send_unix < b)).sum())
            done = requests.t_last_token_unix
            row["requests_completed"] = int(((done >= a) & (done < b)).sum())
            row["errors"] = int(((requests.t_send_unix >= a) & (requests.t_send_unix < b)
                                 & (~requests.success)).sum())

        if gpu_ok:
            win = gpu[(gpu.t_unix >= a) & (gpu.t_unix < b)]
            if not win.empty:
                for col, key in (("sm_active", "sm_active_mean"),
                                 ("pipe_tensor_active", "pipe_tensor_active_mean"),
                                 ("dram_active", "dram_active_mean"),
                                 ("util_gpu_pct", "util_gpu_pct_mean"),
                                 ("sm_clock_mhz", "sm_clock_mhz_mean")):
                    if col in win.columns and win[col].notna().any():
                        row[key] = float(win[col].mean())
                if "sm_active" in win.columns and win.sm_active.notna().any():
                    per_gpu = win.groupby("gpu_uuid", observed=True).sm_active.mean()
                    # p95-p5 across GPUs: under PP, asymmetry is intentional
                    row["sm_active_spread"] = float(per_gpu.quantile(0.95) - per_gpu.quantile(0.05))
                if "power_w" in win.columns and win.power_w.notna().any():
                    row["power_w_sum"] = float(win.groupby("gpu_uuid", observed=True)
                                               .power_w.mean().sum())
                if "mem_used_bytes" in win.columns and win.mem_used_bytes.notna().any():
                    row["mem_used_bytes_max"] = int(win.mem_used_bytes.max())
                row["any_throttle"] = bool(win[["thr_sw_power", "thr_hw_slowdown", "thr_thermal"]]
                                           .fillna(False).to_numpy().any())
        rows.append(row)
    return pd.DataFrame(rows)
