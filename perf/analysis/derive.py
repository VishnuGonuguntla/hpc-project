"""Derived metrics: what makes the dataset useful rather than merely large.

Several of these are *guarded*. Where an input is missing or incomparable the
metric is omitted with a stated reason, never estimated. Specifically:

* MFU needs a published dense FLOPS figure. A40's is not on NVIDIA's product
  page, so A40 MFU is reported as unavailable rather than guessed.
* Per-GPU energy and cost require exclusive use of the GPU; on a shared GPU they
  would describe somebody else's workload.
* Profiling ratios under MIG are suppressed: ``SM_ACTIVE`` has a known defect
  reporting above 100% per instance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _pct(series: pd.Series, q: float) -> float | None:
    s = series.dropna()
    return float(s.quantile(q)) if len(s) else None


@dataclass
class Derived:
    values: dict = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)

    def set(self, key: str, value) -> None:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return
        self.values[key] = value

    def skip(self, key: str, reason: str) -> None:
        self.unavailable[key] = reason

    def as_dict(self) -> dict:
        return {"metrics": self.values, "unavailable": self.unavailable}


def latency(requests: pd.DataFrame, d: Derived) -> None:
    """Client-side arrays are ground truth for these percentiles."""
    ok = requests[requests.success]
    if ok.empty:
        d.skip("latency", "no successful requests")
        return
    for name, col in (("ttft", "ttft_s"), ("e2e", "e2e_s"), ("tpot", "tpot_mean_s")):
        # tpot is None for <=1 output token; dropna, never treat as zero
        s = ok[col].dropna()
        if s.empty:
            d.skip(name, "no values (all requests had <=1 output token?)")
            continue
        d.set(f"{name}_mean_s", float(s.mean()))
        for q in (0.5, 0.9, 0.95, 0.99):
            d.set(f"{name}_p{int(q*100)}_s", float(s.quantile(q)))
        d.set(f"{name}_max_s", float(s.max()))

    # a non-streaming client (perf observe on an agent) has no inter-token gaps at all
    gaps = [np.asarray(x) for x in ok.itl_s if x is not None and len(x)]
    itl = np.concatenate(gaps) if gaps else np.array([])
    if itl.size:
        d.set("itl_p50_s", float(np.quantile(itl, 0.5)))
        d.set("itl_p99_s", float(np.quantile(itl, 0.99)))
        p50 = float(np.quantile(itl, 0.5))
        # smoothness: a request can have healthy TPOT and still stutter badly
        d.set("itl_jitter_ratio", float(np.quantile(itl, 0.99) / p50) if p50 > 0 else None)
        d.set("itl_stalls_over_3x_median", int((itl > 3 * p50).sum()))


def throughput(requests: pd.DataFrame, duration_s: float, d: Derived) -> None:
    ok = requests[requests.success]
    if duration_s <= 0 or ok.empty:
        d.skip("throughput", "empty measure window")
        return
    d.set("duration_s", duration_s)
    d.set("requests_per_s", len(ok) / duration_s)
    d.set("output_tokens_per_s", float(ok.output_tokens.sum()) / duration_s)
    d.set("prompt_tokens_per_s", float(ok.prompt_tokens.sum()) / duration_s)
    d.set("output_tokens_total", int(ok.output_tokens.sum()))
    d.set("mean_output_tokens", float(ok.output_tokens.mean()))
    d.set("mean_prompt_tokens", float(ok.prompt_tokens.mean()))
    d.set("error_rate", float((~requests.success).mean()))


def goodput(requests: pd.DataFrame, duration_s: float, ttft_slo_s: float,
            tpot_slo_s: float, d: Derived) -> None:
    """Requests/sec meeting the SLO -- the real capacity number."""
    ok = requests[requests.success]
    if ok.empty or duration_s <= 0:
        d.skip("goodput", "no successful requests")
        return
    compliant = ok[(ok.ttft_s <= ttft_slo_s) &
                   ((ok.tpot_mean_s.isna()) | (ok.tpot_mean_s <= tpot_slo_s))]
    d.set("slo_ttft_s", ttft_slo_s)
    d.set("slo_tpot_s", tpot_slo_s)
    d.set("goodput_fraction", len(compliant) / len(ok))
    d.set("goodput_requests_per_s", len(compliant) / duration_s)
    # tokens counted only from compliant requests
    d.set("goodput_output_tokens_per_s", float(compliant.output_tokens.sum()) / duration_s)


def littles_law(requests: pd.DataFrame, server_wide: pd.DataFrame,
                measure_window: tuple[float, float] | None, d: Derived,
                server_mean_e2e_s: float | None = None) -> None:
    """Self-check: the SERVER's in-flight count vs the CLIENT's throughput x latency.

    Little's law says mean in-flight work = arrival rate x time in system. The
    value here is that the two sides are *independent* measurements -- the
    server's own scheduler gauges and the client's request timings. Deriving both
    from client data would make this a tautology.

    Two details decide whether it closes:

    * In-flight means ``num_requests_running + num_requests_waiting``. A client's
      end-to-end time includes queueing, so comparing against the running count
      alone understates the server side.
    * It is computed from the raw scrapes inside the measure window, not from the
      1 s grid. On a short run a grid bin is wider than the window itself, so
      binning would average busy time together with the drain that follows.
    * The headline residual uses the server's *own* mean latency, from its
      cumulative histogram -- an entirely different mechanism from the gauge we
      sample. That makes the residual a test of our sampling and window
      arithmetic. The client-side variant is reported alongside, but it carries
      the client's per-request overhead, which is time the server correctly does
      not count as in-flight, so it reads high by construction.

    A residual that does not close points at clock alignment or the measure-window
    boundaries, so it runs on every run and is surfaced in the summary.
    """
    ok = requests[requests.success]
    if ok.empty:
        d.skip("littles_law", "no successful requests")
        return
    span = float(ok.t_last_token_unix.max() - ok.t_send_unix.min())
    if span <= 0:
        d.skip("littles_law", "zero span")
        return

    rate = len(ok) / span
    d.set("concurrency_predicted_client", rate * float(ok.e2e_s.mean()))
    predicted = (rate * server_mean_e2e_s) if server_mean_e2e_s else None
    if predicted:
        d.set("concurrency_predicted_server", predicted)

    if server_wide.empty or "num_requests_running" not in server_wide:
        d.skip("littles_law_residual", "no server scheduler gauges were collected")
        return

    # The gauge is averaged over the same span the rate is taken over: an agent's requests come
    # in bursts inside a longer measure window (job 1922944: 8.5 s of requests in a 29.6 s window
    # gave a 71 % residual although both sides agreed over one window).
    w = server_wide
    m0, m1 = float(ok.t_send_unix.min()), float(ok.t_last_token_unix.max())
    if measure_window is not None:
        m0, m1 = max(m0, measure_window[0]), min(m1, measure_window[1])
    w = w[(w.t_unix >= m0) & (w.t_unix <= m1)]
    if w.empty:
        d.skip("littles_law_residual", "no server samples inside the requests' span")
        return

    running = w.num_requests_running.fillna(0)
    waiting = (w.num_requests_waiting.fillna(0) if "num_requests_waiting" in w
               else pd.Series(0.0, index=w.index))
    measured = float((running + waiting).mean())
    d.set("concurrency_server_inflight", measured)
    d.set("concurrency_server_running", float(running.mean()))
    d.set("concurrency_server_waiting", float(waiting.mean()))
    d.set("n_server_samples_in_window", int(len(w)))
    if predicted and predicted > 0:
        d.set("littles_law_residual", abs(measured - predicted) / predicted)
    else:
        d.skip("littles_law_residual",
               "needs the server's own mean e2e from its histogram diff")
    client_pred = d.values.get("concurrency_predicted_client")
    if client_pred and client_pred > 0:
        d.set("littles_law_residual_client", abs(measured - client_pred) / client_pred)


def gpu(gpu_df: pd.DataFrame, devices: pd.DataFrame, duration_s: float,
        output_tokens: int, usd_per_gpu_hour: float, d: Derived) -> None:
    if gpu_df.empty:
        d.skip("gpu", "no GPU samples (collectors disabled, or no agent)")
        return
    owned = devices[devices.owned_by_server] if "owned_by_server" in devices else devices
    uuids = set(owned.gpu_uuid) if "gpu_uuid" in owned else set()
    g = gpu_df[gpu_df.gpu_uuid.isin(uuids)] if uuids else gpu_df
    if g.empty:
        d.skip("gpu", "no samples for GPUs owned by this server")
        return

    n_gpus = g.gpu_uuid.nunique()
    d.set("n_gpus", int(n_gpus))
    d.set("gpu_source", str(g.source.iloc[0]))

    mig_on = bool(owned.mig_mode.fillna(False).any()) if "mig_mode" in owned else False
    if mig_on:
        d.skip("profiling_ratios",
               "MIG is enabled: DCGM SM_ACTIVE has a known defect reporting >100% "
               "per instance, so profiling ratios are not trustworthy here")

    for col, key in (("sm_active", "sm_active_mean"),
                     ("sm_occupancy", "sm_occupancy_mean"),
                     ("pipe_tensor_active", "pipe_tensor_active_mean"),
                     ("dram_active", "dram_active_mean"),
                     ("util_gpu_pct", "util_gpu_pct_mean")):
        if col in g and g[col].notna().any() and not (mig_on and col != "util_gpu_pct"):
            d.set(key, float(g[col].mean()))

    # the utilization illusion: naive dashboards report the first, not the second
    if {"util_gpu_pct", "sm_active"} <= set(g.columns) and not mig_on:
        if g.util_gpu_pct.notna().any() and g.sm_active.notna().any():
            d.set("util_illusion", float(g.util_gpu_pct.mean() / 100.0 - g.sm_active.mean()))
    elif "sm_active" not in g or g.sm_active.isna().all():
        d.skip("util_illusion",
               "needs DCGM SM_ACTIVE; the NVML fallback cannot measure SM activity")

    # bound-by classifier
    sm = d.values.get("sm_active_mean")
    tc = d.values.get("pipe_tensor_active_mean")
    dr = d.values.get("dram_active_mean")
    if None not in (sm, tc, dr):
        if sm < 0.3 and tc < 0.1 and dr < 0.2 and (d.values.get("util_gpu_pct_mean") or 0) > 90:
            verdict = "starvation"       # launch overhead / CPU-bound scheduler
        elif dr >= tc * 1.5:
            verdict = "memory_bandwidth_bound"   # expected for decode
        elif tc > dr:
            verdict = "compute_bound"            # expected for prefill
        else:
            verdict = "mixed"
        d.set("bound_by", verdict)

    for col, key in (("power_w", "power_w_mean_per_gpu"),
                     ("sm_clock_mhz", "sm_clock_mhz_mean"),
                     ("temp_gpu_c", "temp_gpu_c_mean")):
        if col in g and g[col].notna().any():
            d.set(key, float(g[col].mean()))

    if {"sm_clock_mhz"} <= set(g.columns) and "max_sm_clock_mhz" in owned:
        mx = owned.max_sm_clock_mhz.dropna()
        if len(mx) and g.sm_clock_mhz.notna().any():
            d.set("clock_droop", float(1 - g.sm_clock_mhz.mean() / float(mx.iloc[0])))

    thr_cols = [c for c in ("thr_sw_power", "thr_hw_slowdown", "thr_thermal") if c in g]
    if thr_cols:
        any_thr = g[thr_cols].fillna(False).to_numpy().any(axis=1)
        d.set("throttled_sample_fraction", float(any_thr.mean()))
        for c in thr_cols:
            d.set(f"{c}_fraction", float(g[c].fillna(False).mean()))

    exclusive = bool(owned.exclusive.fillna(False).all()) if "exclusive" in owned else False

    # energy: diff the monotone counter per GPU, never integrate power
    if "energy_mj" in g and g.energy_mj.notna().any():
        if not exclusive:
            d.skip("energy", "GPU is not exclusively ours: energy would include "
                             "another process's work")
        else:
            per = g.dropna(subset=["energy_mj"]).groupby("gpu_uuid", observed=True).energy_mj
            total_mj = float((per.max() - per.min()).sum())
            d.set("energy_j", total_mj / 1000.0)
            if output_tokens > 0:
                d.set("joules_per_mtok", (total_mj / 1000.0) / output_tokens * 1e6)
                d.set("kwh_per_mtok", (total_mj / 1000.0) / 3.6e6 / output_tokens * 1e6)

    if usd_per_gpu_hour > 0 and duration_s > 0 and output_tokens > 0:
        if not exclusive:
            d.skip("cost", "GPU is not exclusively ours")
        else:
            cost = usd_per_gpu_hour * n_gpus * (duration_s / 3600.0)
            d.set("usd_per_mtok", cost / output_tokens * 1e6)
            gp = d.values.get("goodput_output_tokens_per_s")
            if gp and gp > 0:
                good_tokens = gp * duration_s
                # cost per SLO-compliant Mtok: the number that actually matters
                d.set("usd_per_mtok_goodput", cost / good_tokens * 1e6)
    elif usd_per_gpu_hour <= 0:
        d.skip("cost", "slo.usd_per_gpu_hour is 0: set it to enable cost metrics")


def roofline(devices: pd.DataFrame, d: Derived, dtype: str, quantization: str | None) -> None:
    """Bandwidth-normalized throughput and MFU, each guarded by its inputs."""
    owned = devices[devices.owned_by_server] if "owned_by_server" in devices else devices
    if owned.empty:
        d.skip("roofline", "no owned GPUs")
        return
    sku = owned.iloc[0]
    d.set("gpu_name", str(sku.get("gpu_name")))
    d.set("sku_key", str(sku.get("sku_key")))
    effective_dtype = quantization or dtype
    d.set("effective_dtype", effective_dtype)

    bw = sku.get("peak_hbm_bw_gbps")
    tok_s = d.values.get("output_tokens_per_s")
    n_gpus = d.values.get("n_gpus") or len(owned)
    if bw and tok_s:
        per_gpu = tok_s / n_gpus
        d.set("output_tokens_per_s_per_gpu", per_gpu)
        # across A40/A100/H100 this should be ~constant for one model+dtype,
        # because decode is bandwidth-bound. A deviation is a finding.
        d.set("tokens_per_s_per_tbps", per_gpu / (float(bw) / 1000.0))
    elif not bw:
        d.skip("tokens_per_s_per_tbps",
               f"peak_hbm_bw_gbps unknown for {sku.get('gpu_name')!r}; add it to config/gpus.toml")

    peak = sku.get("peak_flops_fp8") if effective_dtype == "fp8" else sku.get("peak_flops_bf16")
    if effective_dtype == "fp8" and not sku.get("supports_fp8"):
        d.skip("mfu", f"{sku.get('gpu_name')!r} has no FP8 tensor cores, but the run "
                      f"requested fp8 -- check the model profile")
    elif peak is None or (isinstance(peak, float) and math.isnan(peak)):
        d.skip("mfu", f"dense peak FLOPS for {effective_dtype} is not published for "
                      f"{sku.get('gpu_name')!r}; fill config/gpus.toml from the datasheet "
                      f"before reporting MFU")
    else:
        d.set("peak_flops_dense_tflops", float(peak))


def compare_guard(left: dict, right: dict) -> list[str]:
    """Reasons two runs must not be compared. Empty list means comparable."""
    problems = []
    lm, rm = left.get("metrics", {}), right.get("metrics", {})
    if lm.get("effective_dtype") != rm.get("effective_dtype"):
        problems.append(
            f"dtype differs ({lm.get('effective_dtype')} vs {rm.get('effective_dtype')}): "
            "an FP8 H100 run against a BF16 A100 run looks like a hardware win "
            "that is really a dtype change")
    lh, rh = left.get("le_set_hashes", {}), right.get("le_set_hashes", {})
    shared = set(lh) & set(rh)
    bad = [m for m in shared if lh[m] != rh[m]]
    if bad:
        problems.append(f"histogram bucket edges differ for {sorted(bad)[:3]}: "
                        "bucket-derived percentiles are not comparable")
    return problems


def server_histograms(hist_windows: pd.DataFrame, d: Derived) -> None:
    """The server's own distributions over the measure window, from the histogram diffs.

    For a client that does not stream (a coding agent under ``perf observe``) these
    are the only TTFT, ITL, queue, prefill and decode numbers. Means are exact;
    percentiles come from buckets, so they are given as [lower, upper] bounds.
    Units follow the metric name (``..._seconds`` or ``..._tokens``).
    """
    for row in hist_windows.itertuples():
        if not row.n:
            continue
        name = "server_" + str(row.metric).removeprefix("vllm:")
        d.set(name + "_n", int(row.n))
        if pd.notna(row.mean_s):
            d.set(name + "_mean", float(row.mean_s))
        for q in (50, 95, 99):
            for side in ("lower", "upper"):
                v = getattr(row, f"p{q}_{side}", None)
                if v is not None and pd.notna(v):
                    d.set(f"{name}_p{q}_{side}", float(v))


def all_metrics(requests: pd.DataFrame, server: pd.DataFrame, gpu_df: pd.DataFrame,
                devices: pd.DataFrame, grid: pd.DataFrame, manifest: dict,
                server_wide: pd.DataFrame | None = None,
                hist_windows: pd.DataFrame | None = None) -> Derived:
    d = Derived()
    if server_wide is None:
        from perf.analysis.align import server_wide as _wide
        server_wide = _wide(server)
    spec = manifest.get("resolved_spec", {})
    slo = spec.get("slo", {}) or {}
    srv = spec.get("server", {}) or {}
    timing = manifest.get("timing", {}) or {}
    duration = float(timing.get("measure_duration_s") or 0.0)

    if requests.empty or "success" not in requests.columns:
        d.skip("requests", "requests.parquet is empty or missing: nothing was measured")
        measured = pd.DataFrame({
            **{c: pd.Series(dtype="float64") for c in
               ("ttft_s", "e2e_s", "tpot_mean_s", "prompt_tokens", "output_tokens",
                "t_send_unix", "t_last_token_unix")},
            "success": pd.Series(dtype="bool"),
            "phase": pd.Series(dtype="object"),
            "itl_s": pd.Series(dtype="object"),
        })
    elif "phase" in requests.columns:
        measured = requests[requests.phase == "measure"]
    else:
        measured = requests

    window = None
    if timing.get("t_measure_start") and timing.get("t_measure_end"):
        window = (float(timing["t_measure_start"]), float(timing["t_measure_end"]))

    latency(measured, d)
    throughput(measured, duration, d)
    goodput(measured, duration, float(slo.get("ttft_p95_s", 0.5)),
            float(slo.get("tpot_p95_s", 0.05)), d)
    server_e2e = None
    if hist_windows is not None and not hist_windows.empty:
        from perf.collectors import registry as _R
        row = hist_windows[hist_windows.metric == _R.E2E]
        if len(row) and pd.notna(row.mean_s.iloc[0]):
            server_e2e = float(row.mean_s.iloc[0])
            d.set("server_mean_e2e_s", server_e2e)
        server_histograms(hist_windows, d)
    littles_law(measured, server_wide, window, d, server_mean_e2e_s=server_e2e)
    gpu(gpu_df, devices, duration, int(d.values.get("output_tokens_total") or 0),
        float(slo.get("usd_per_gpu_hour", 0.0)), d)
    roofline(devices, d, str(srv.get("dtype", "bfloat16")), srv.get("quantization"))

    counters = manifest.get("counters", {}) or {}
    hit = counters.get("prefix_cache_hit_rate")
    if hit is not None:
        d.set("prefix_cache_hit_rate", float(hit))   # delta-based, not raw cumulative
    return d
