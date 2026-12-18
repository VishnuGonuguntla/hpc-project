"""perf observe: our collectors around someone else's requests (a coding agent)."""
import asyncio
import json
import time

import httpx
import pytest

from perf.analysis.run import Run
from perf.ingest.validate import validate
from perf.observe import read_requests
from perf.runner import Runner


async def fake_agent(base_url: str, log, n: int = 12) -> None:
    """One request at a time with idle gaps (the agent running its tools), like agent.py."""
    async with httpx.AsyncClient(base_url=base_url, timeout=30) as c:
        for i in range(n):
            t0 = time.time()
            async with c.stream("POST", "/v1/completions", json={
                    "model": "mock/Qwen3-8B", "prompt": "x " * 200, "max_tokens": 16,
                    "stream": True}) as r:
                async for _ in r.aiter_lines():
                    pass
            log.write(json.dumps({"request_id": f"step{i}", "t_send_unix": t0,
                                  "t_last_token_unix": time.time(), "success": r.status_code == 200,
                                  "http_status": r.status_code, "output_tokens": 16}) + "\n")
            log.flush()
            await asyncio.sleep(0.05)


@pytest.fixture
def observed(mock_server, run_spec, tmp_path):
    log_path = tmp_path / "requests.jsonl"
    runner = Runner(run_spec, run_spec.runs_root)

    async def client() -> list[dict]:
        with log_path.open("w") as log:
            await fake_agent(mock_server.base_url, log)
        return read_requests(log_path)

    manifest = asyncio.run(runner.run(external=client))
    return manifest, Run(runner.paths.root)


def test_observe_passes_every_invariant(observed):
    manifest, run = observed
    assert manifest["status"] == "ok", manifest["invalid_reasons"]
    report = validate(run)
    assert report.ok, report.describe()
    # the keystone check ran: server histogram count == the agent's 12 requests
    assert any("histogram count delta" in c.name and c.ok for c in report.checks)


def test_observe_rows_are_the_agents(observed):
    manifest, run = observed
    req = run.requests
    assert len(req) == 12 and manifest["counts"]["requests_total"] == 12
    assert set(req.loadgen) == {"agent"} and set(req.phase) == {"measure"}
    assert req.ttft_s.isna().all()          # non-streaming client: no client-side TTFT
    assert (req.e2e_s > 0).all()


def test_unknown_key_is_an_error(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"t_send_unix": 1, "t_last_token_unix": 2, "success": True,
                             "tokens_out": 5}) + "\n")
    with pytest.raises(ValueError, match="tokens_out"):
        read_requests(p)


def test_missing_required_key_is_an_error(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"t_send_unix": 1, "success": True}) + "\n")
    with pytest.raises(ValueError, match="t_last_token_unix"):
        read_requests(p)


def test_no_log_means_no_requests(tmp_path):
    assert read_requests(tmp_path / "absent.jsonl") == []


def test_server_side_distributions_in_summary(observed):
    """The agent does not stream, so the server's TTFT/queue come from the histograms."""
    _, run = observed
    m = run.summary()["metrics"]
    assert m["server_time_to_first_token_seconds_n"] == 12
    assert m["server_time_to_first_token_seconds_mean"] > 0
    assert m["server_time_to_first_token_seconds_p95_lower"] <= m["server_time_to_first_token_seconds_p95_upper"]
    assert "server_request_queue_time_seconds_mean" in m
