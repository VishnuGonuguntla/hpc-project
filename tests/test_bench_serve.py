"""The `vllm bench serve` wrapper.

Exact JSON key names are version-dependent, so the parser accepts the spellings
bench has used and the test pins the behaviour we rely on.
"""
import json

import pytest

from perf.load.bench_serve import BenchServeRunner, parse_result


def test_argv_requests_detailed_per_request_arrays():
    r = BenchServeRunner("http://gpu01:8000", "Qwen/Qwen3-8B")
    argv = r.argv(result_dir="/tmp", result_filename="r.json", num_prompts=100,
                  input_len=512, output_len=64, request_rate=8.0, concurrency=32,
                  metadata={"run_id": "abc"})
    assert "--save-detailed" in argv          # without it there are no per-request arrays
    assert "--save-result" in argv
    assert argv[argv.index("--request-rate") + 1] == "8.0"
    assert argv[argv.index("--max-concurrency") + 1] == "32"
    assert "run_id=abc" in argv
    assert argv[argv.index("--base-url") + 1] == "http://gpu01:8000"


def test_taskset_is_applied_and_visible():
    """Pinning the client off the scheduler's cores changes the TTFT you measure."""
    r = BenchServeRunner("http://x:8000", "m", taskset_cpus="16-31")
    argv = r.argv(result_dir="/tmp", result_filename="r.json", num_prompts=1,
                  input_len=1, output_len=1)
    assert argv[:3] == ["taskset", "-c", "16-31"]


def test_parse_result_recomputes_tpot_with_our_definition(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({
        "ttfts": [0.10, 0.20],
        "e2els": [1.10, 2.20],
        "output_lens": [11, 21],
        "input_lens": [100, 200],
        "tpots": [999.0, 999.0],              # deliberately wrong: must be ignored
        "itls": [[0.1] * 10, [0.1] * 20],
    }))
    res = parse_result(p, run_id="run1")
    assert res.n == 2
    a, b = res.records
    # (e2e - ttft) / (out - 1), not bench's value
    assert a["tpot_mean_s"] == pytest.approx((1.10 - 0.10) / 10)
    assert b["tpot_mean_s"] == pytest.approx((2.20 - 0.20) / 20)
    assert a["loadgen"] == "vllm-bench"
    assert a["success"] and b["success"]


def test_parse_result_ids_are_positional_and_not_joinable(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"ttfts": [0.1], "e2els": [1.0], "output_lens": [5]}))
    rec = parse_result(p, run_id="run1").records[0]
    # bench gives no request ids, so ours is synthetic and must not be joined on
    assert rec["request_id"] == "bench-0"
    assert rec["t_send_unix"] is None


def test_parse_result_accepts_alternate_key_spellings(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"ttft": [0.1], "latencies": [1.0], "generated_lens": [5]}))
    res = parse_result(p, run_id="r")
    assert res.n == 1 and res.records[0]["ttft_s"] == pytest.approx(0.1)


def test_parse_result_rows_fit_the_requests_schema(tmp_path):
    from perf.ingest import schema
    from perf.ingest.writer import write
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"ttfts": [0.1, 0.2], "e2els": [1.0, 2.0],
                             "output_lens": [5, 6], "input_lens": [50, 60],
                             "itls": [[0.1] * 4, [0.1] * 5]}))
    rows = parse_result(p, run_id="r").records
    out = write(tmp_path / "requests.parquet", rows, schema.REQUESTS)
    import pyarrow.parquet as pq
    assert pq.read_table(out).schema.equals(schema.REQUESTS)
