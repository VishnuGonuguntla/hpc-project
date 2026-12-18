"""Deliberate failures. Each of these has a silent variant that produces
plausible-looking numbers, which is why the guard has to be tested too.
"""
import asyncio
import math

import pytest

from perf.collectors import registry as R
from perf.collectors.promtext import parse
from perf.collectors.vllm_metrics import Scrape
from perf.ingest.histdiff import CounterResetError
from perf.runner import Runner


def _snapshot(ttft_counts, total, seq=0, kind="boundary"):
    """A minimal /metrics text with one histogram, as cumulative counts."""
    edges = ["0.1", "0.5", "+Inf"]
    lines = [f"# TYPE {R.E2E} histogram"]
    for le, n in zip(edges, ttft_counts):
        lines.append(f'{R.E2E}_bucket{{le="{le}",model_name="m"}} {n}')
    lines += [f'{R.E2E}_sum{{model_name="m"}} {total}',
              f'{R.E2E}_count{{model_name="m"}} {ttft_counts[-1]}']
    text = "\n".join(lines)
    return Scrape(seq=seq, t_unix=0.0, t_mono_ns=0, rtt_s=0.0, kind=kind,
                  phase="barrier", samples=list(parse(text)), text=text)


@pytest.fixture
def runner(tmp_path):
    from perf.config import RunSpec
    return Runner(RunSpec(runs_root=str(tmp_path / "runs")), runs_root=tmp_path / "runs")


def test_counter_reset_marks_run_invalid_and_drops_the_metric(runner):
    """A server restart mid-run must invalidate, not quietly clamp to zero."""
    before = _snapshot([100, 180, 200], 60.0)
    after = _snapshot([5, 8, 10], 3.0)          # restarted: counters went backwards
    rows = runner._diff_histograms(before, after)
    assert "counter_reset" in runner.invalid_reasons
    assert not any(r["metric"] == R.E2E for r in rows)
    assert any("counter reset" in w for w in runner.warnings)


def test_bucket_edge_change_marks_run_invalid(runner):
    before = _snapshot([100, 180, 200], 60.0)
    text = (f"# TYPE {R.E2E} histogram\n"
            f'{R.E2E}_bucket{{le="0.2",model_name="m"}} 300\n'
            f'{R.E2E}_bucket{{le="+Inf",model_name="m"}} 400\n'
            f'{R.E2E}_sum{{model_name="m"}} 90.0\n'
            f'{R.E2E}_count{{model_name="m"}} 400\n')
    after = Scrape(seq=1, t_unix=0.0, t_mono_ns=0, rtt_s=0.0, kind="boundary",
                   phase="barrier", samples=list(parse(text)), text=text)
    rows = runner._diff_histograms(before, after)
    assert "histogram_invariant" in runner.invalid_reasons
    assert not rows


def test_healthy_diff_produces_a_row_and_stays_valid(runner):
    before = _snapshot([100, 180, 200], 60.0)
    after = _snapshot([150, 280, 320], 102.0)
    rows = runner._diff_histograms(before, after)
    assert runner.invalid_reasons == []
    row = next(r for r in rows if r["metric"] == R.E2E)
    assert row["n"] == 120
    assert row["mean_s"] == pytest.approx(42.0 / 120)


def test_counter_delta_reset_is_recorded(runner):
    before = _snapshot([1, 1, 1], 1.0)
    after = _snapshot([1, 1, 1], 1.0)
    # inject a monotone counter that goes backwards
    text_b = f'# TYPE {R.PROMPT_TOKENS} counter\n{R.PROMPT_TOKENS}{{model_name="m"}} 5000\n'
    text_a = f'# TYPE {R.PROMPT_TOKENS} counter\n{R.PROMPT_TOKENS}{{model_name="m"}} 12\n'
    b = Scrape(seq=0, t_unix=0, t_mono_ns=0, rtt_s=0, kind="boundary", phase="b",
               samples=list(parse(text_b)), text=text_b)
    a = Scrape(seq=1, t_unix=0, t_mono_ns=0, rtt_s=0, kind="boundary", phase="b",
               samples=list(parse(text_a)), text=text_a)
    runner._diff_counters(b, a)
    assert "counter_reset" in runner.invalid_reasons


def test_metric_contract_rejects_a_deprecated_name():
    """A stale name returns nothing rather than erroring, so we must assert it."""
    good = set(R.REQUIRED_GAUGES) | set(R.REQUIRED_COUNTERS) | set(R.REQUIRED_HISTOGRAMS)
    stale = (good - {R.KV_CACHE_USAGE}) | {"vllm:gpu_cache_usage_perc"}
    with pytest.raises(R.MetricContractError) as exc:
        R.assert_contract(stale)
    assert "gpu_cache_usage_perc" in str(exc.value)
    assert R.KV_CACHE_USAGE in str(exc.value)


def test_invalid_run_emits_no_run_level_numbers(tmp_path):
    """The whole point: an invalid run's numbers look fine, so refuse to print them."""
    from perf.analysis.run import Run
    import json
    root = tmp_path / "runs" / "2026-01-01" / "x"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({
        "run_id": "x", "status": "invalid", "invalid_reasons": ["counter_reset"],
        "warnings": ["counter reset on vllm:e2e_request_latency_seconds"],
        "spec_hash": "deadbeef", "timing": {}, "resolved_spec": {},
    }))
    run = Run(root)
    s = run.summary()
    assert s["metrics"] == {}
    assert "counter_reset" in s["metrics_suppressed"]
    forced = run.summary(force=True)
    assert forced.get("forced") is True
