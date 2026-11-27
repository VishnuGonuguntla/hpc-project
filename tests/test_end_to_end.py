"""Stage-1 verification: the whole collection path, without a GPU.

The keystone assertion is that the server's histogram count delta equals the
client's successful-request count *exactly*. That single integer comparison ties
together the client clock, the server clock, the Prometheus parser, the drain
barriers and the diffing arithmetic. If it holds, the plumbing is right.
"""
import asyncio
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from perf.analysis.run import Run, find_runs
from perf.collectors import registry as R
from perf.ingest import schema
from perf.ingest.validate import validate
from perf.runner import run_once


@pytest.fixture(scope="module")
def completed(request):
    """One real run, reused by every assertion in this module."""
    mock_server = request.getfixturevalue("mock_server")
    spec = request.getfixturevalue("run_spec")
    manifest = asyncio.run(run_once(spec, runs_root=spec.runs_root))
    run = Run(find_runs(spec.runs_root)[-1])
    return manifest, run


@pytest.fixture(scope="module")
def mock_server():
    from tests.conftest import MockServer
    s = MockServer(max_num_seqs=16, kv_blocks=8192, step_s=0.005).start()
    try:
        yield s
    finally:
        s.stop()


@pytest.fixture(scope="module")
def run_spec(mock_server, tmp_path_factory):
    from perf.config import CollectSpec, RunSpec, ServerSpec, WorkloadProfile
    return RunSpec(
        server=ServerSpec(name="mock", base_url=mock_server.base_url,
                          model="mock/Qwen3-8B", max_num_seqs=16),
        # long enough that the measure window holds plenty of scrapes: with only a
        # handful, the mean in-flight count is too noisy for Little's law to close
        workload=WorkloadProfile(name="test", n_requests=200, warmup_requests=16,
                                 concurrency=8, input_len=256, output_len=24),
        collect=CollectSpec(metrics_interval_s=0.05, gpu_interval_s=0.05,
                            gpu_backend="synthetic", synthetic_gpus=2),
        runs_root=str(tmp_path_factory.mktemp("runs")),
    )


# --- 1. artifacts -----------------------------------------------------------
def test_every_table_exists_and_matches_its_schema(completed):
    _, run = completed
    for name, path in (("requests", run.root / "requests.parquet"),
                       ("server_samples", run.root / "server_samples.parquet"),
                       ("gpu_samples", run.root / "gpu_samples.parquet"),
                       ("devices", run.root / "devices.parquet"),
                       ("events", run.root / "events.parquet"),
                       ("hist_windows", run.root / "hist_windows.parquet")):
        assert path.exists(), f"{name} missing"
        assert pq.read_table(path).schema.equals(schema.ALL[name]), f"{name} schema drift"


def test_raw_scrapes_are_archived(completed):
    """The gzipped raw text is the only recourse if the parser turns out wrong."""
    _, run = completed
    raw = sorted((run.root / "raw" / "metrics").glob("*.prom.gz"))
    assert len(raw) >= 3
    assert any("boundary" in p.name for p in raw)


def test_run_is_valid(completed):
    manifest, _ = completed
    assert manifest["status"] == "ok", manifest["invalid_reasons"]


# --- 2. the keystone --------------------------------------------------------
def test_histogram_count_delta_equals_client_request_count(completed):
    _, run = completed
    e2e = run.hist_windows[run.hist_windows.metric == R.E2E]
    assert len(e2e) == 1
    measured = run.requests[(run.requests.phase == "measure") & run.requests.success]
    assert float(e2e.n.iloc[0]) == pytest.approx(len(measured), abs=0.5)


# --- 3. server mean agrees with client mean ---------------------------------
def test_histogram_mean_matches_client_mean(completed):
    """The client measures slightly more than the server: that gap IS the overhead."""
    _, run = completed
    e2e = run.hist_windows[run.hist_windows.metric == R.E2E]
    measured = run.requests[(run.requests.phase == "measure") & run.requests.success]
    server_mean = float(e2e.mean_s.iloc[0])
    client_mean = float(measured.e2e_s.mean())
    gap = client_mean - server_mean
    # sign matters: the server cannot legitimately report more than the client saw
    assert gap >= -1e-3, "server reported higher latency than the client observed"
    assert gap < max(0.05 * client_mean, 0.030), f"gap {gap*1000:.1f}ms exceeds budget"


# --- 4. client recovers the mock's injected ground truth --------------------
def test_measured_tpot_recovers_the_engine_step_time(completed, mock_server):
    """The mock decodes one token per `step_s`, so TPOT must land on it."""
    _, run = completed
    measured = run.requests[(run.requests.phase == "measure") & run.requests.success]
    tpot = measured.tpot_mean_s.dropna()
    assert len(tpot)
    assert float(tpot.median()) == pytest.approx(mock_server.cfg.step_s, rel=0.5)


def test_itl_has_one_gap_per_token_interval(completed):
    _, run = completed
    row = run.requests[run.requests.success].iloc[0]
    assert len(row.itl_s) == row.output_tokens - 1


# --- 5. Little's law --------------------------------------------------------
def test_littles_law_closes(completed):
    """Server's own batch-size gauge vs the client's throughput x latency."""
    _, run = completed
    d = run.derived().values
    resid = d.get("littles_law_residual")
    assert resid is not None, run.derived().unavailable
    assert d["concurrency_server_inflight"] > 0
    assert resid < 0.10, (
        f"residual {resid:.3f}: server in-flight={d['concurrency_server_inflight']:.2f} "
        f"vs rate x server mean e2e={d['concurrency_predicted_server']:.2f} -- clock "
        f"alignment or measure-window boundaries are wrong")
    # The client's predicted concurrency must exceed the server's, because the
    # client's e2e includes its own overhead. (The *residuals* have no such
    # ordering once the server-side one is already near zero.)
    assert d["concurrency_predicted_client"] >= d["concurrency_predicted_server"]


# --- 6. window_agg matches a naive implementation ---------------------------
def test_window_agg_matches_naive_loop(completed):
    from perf.analysis.align import window_agg
    _, run = completed
    req = run.requests[run.requests.success].head(12).reset_index(drop=True)
    gpu = run.gpu.dropna(subset=["t_unix", "sm_active"])
    fast = window_agg(req, gpu, "sm_active", how="mean")

    per_t = gpu.groupby("t_unix", observed=True).sm_active.mean().sort_index()
    naive = []
    for _, r in req.iterrows():
        lo, hi = r.t_send_unix, r.t_last_token_unix
        sel = per_t[(per_t.index >= lo) & (per_t.index <= hi)]
        naive.append(sel.mean() if len(sel) else math.nan)
    for a, b in zip(fast.tolist(), naive):
        if math.isnan(a) and math.isnan(b):
            continue
        assert a == pytest.approx(b, rel=1e-9)


# --- 7. sampling health -----------------------------------------------------
def test_achieved_sampling_intervals_are_close_to_requested(completed):
    manifest, _ = completed
    scrape = manifest["collectors"]["scrape"]
    assert scrape["gap_p99_s"] < 2 * manifest["collectors"]["metrics_interval_s"]
    gpu = manifest["gpu"]["sampling"]
    assert gpu["p99_s"] < 2 * gpu["requested_s"]
    assert gpu["skipped"] == 0


# --- alignment and derived --------------------------------------------------
def test_asof_attach_stamps_server_state_without_inventing_data(completed):
    _, run = completed
    df = run.requests_with_server_state()
    assert "kv_cache_usage_at_send" in df
    attached = df.kv_cache_usage_at_send.notna()
    assert attached.any(), "no request got server state attached"
    vals = df.loc[attached, "kv_cache_usage_at_send"]
    assert ((vals >= 0) & (vals <= 1)).all()


def test_grid_is_built_and_counts_reconcile(completed):
    _, run = completed
    grid = run.grid
    assert not grid.empty
    assert grid.requests_sent.sum() == len(run.requests)


def test_utilization_illusion_is_reported(completed):
    """util_gpu_pct says ~100 while sm_active is far lower: the point of the metric."""
    _, run = completed
    d = run.derived().values
    assert "util_illusion" in d
    assert d["util_illusion"] > 0.2
    assert d["util_gpu_pct_mean"] / 100.0 > d["sm_active_mean"]


def test_decode_is_classified_memory_bandwidth_bound(completed):
    _, run = completed
    assert run.derived().values.get("bound_by") == "memory_bandwidth_bound"


def test_prefix_cache_hit_rate_is_delta_based(completed):
    manifest, run = completed
    rate = run.derived().values.get("prefix_cache_hit_rate")
    assert rate is not None and 0.0 <= rate <= 1.0


def test_all_invariants_pass(completed):
    _, run = completed
    report = validate(run)
    assert report.ok, "\n" + report.describe()
