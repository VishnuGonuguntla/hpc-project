import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import anyio
import httpx2
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route

HERE = Path(__file__).parent
PROXY = HERE / "llm_proxy.py"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------- LLM proxy ----------

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_port(port, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"nothing listening on {port}")


CHUNK_PAUSE = 0.3


async def fake_model(request):
    auth_ok = request.headers.get("authorization") == "Bearer secret-123"

    async def chunks():
        for i in range(3):
            yield f"data: chunk{i} auth_ok={auth_ok}\n\n".encode()
            await anyio.sleep(CHUNK_PAUSE)

    return StreamingResponse(chunks(), media_type="text/event-stream")


@pytest.fixture
def proxy(tmp_path, request):
    """Fake model + proxy; parametrize indirectly with extra env vars (the API keys)."""
    env = os.environ | getattr(request, "param", {})
    up_port, proxy_port = free_port(), free_port()
    upstream = uvicorn.Server(uvicorn.Config(
        Starlette(routes=[Route("/v1/chat/completions", fake_model, methods=["POST"])]),
        port=up_port, log_level="warning"))
    threading.Thread(target=upstream.run, daemon=True).start()
    log = tmp_path / "llm.jsonl"
    proc = subprocess.Popen([sys.executable, str(PROXY), "--upstream", f"http://127.0.0.1:{up_port}",
                             "--port", str(proxy_port), "--log", str(log)], env=env)
    try:
        wait_for_port(up_port)
        wait_for_port(proxy_port)
        yield f"http://127.0.0.1:{proxy_port}", log
    finally:
        proc.terminate()
        proc.wait()
        upstream.should_exit = True


def test_proxy_streams_unbuffered_and_records(proxy):
    url, log = proxy
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    received, arrivals = b"", []
    t0 = time.time()
    with httpx2.stream("POST", f"{url}/v1/chat/completions", json=body,
                       headers={"Authorization": "Bearer secret-123"}) as resp:
        for chunk in resp.iter_raw():
            arrivals.append(time.time() - t0)
            received += chunk
    total = time.time() - t0

    expected = b"".join(f"data: chunk{i} auth_ok=True\n\n".encode() for i in range(3))
    assert received == expected  # byte-identical, and the key reached the model server
    assert arrivals[0] < total - 2 * CHUNK_PAUSE + 0.15  # first chunk did not wait for the rest

    (record,) = read_jsonl(log)
    # streamed without include_usage: the proxy asks for token counts and says so
    assert record["request"] == body | {"stream_options": {"include_usage": True}} and record["status"] == 200
    assert record["injected"] == ["stream_options.include_usage"]
    assert record["response"] == expected.decode()
    # one [time, end offset] per chunk, so every event's arrival time is known
    assert [end for _, end in record["chunks"]] == [len(expected) * (i + 1) // 3 for i in range(3)]
    gaps = [b[0] - a[0] for a, b in zip(record["chunks"], record["chunks"][1:])]
    assert all(g >= CHUNK_PAUSE - 0.05 for g in gaps)
    assert record["t_start"] <= record["t_first_byte"] < record["t_end"]
    assert record["t_end"] - record["t_first_byte"] >= 2 * CHUNK_PAUSE - 0.05
    assert "secret-123" not in log.read_text()


@pytest.mark.parametrize("proxy", [{"UPSTREAM_API_KEY": "secret-123"}], indirect=True)
def test_proxy_replaces_client_key_with_upstream_key(proxy):
    url, log = proxy
    resp = httpx2.post(f"{url}/v1/chat/completions", json={"model": "m"},
                       headers={"Authorization": "Bearer void"})
    assert "auth_ok=True" in resp.text  # the model server got the proxy's key, not the client's
    assert "secret-123" not in log.read_text()


@pytest.mark.parametrize("proxy", [{"UPSTREAM_API_KEY": "secret-123", "CLIENT_API_KEY": "client-1"}], indirect=True)
def test_proxy_refuses_wrong_client_key(proxy):
    url, log = proxy
    for headers in ({}, {"Authorization": "Bearer void"}):
        assert httpx2.post(f"{url}/v1/chat/completions", json={}, headers=headers).status_code == 401
    assert log.read_text() == ""  # refused calls are not model requests
    resp = httpx2.post(f"{url}/v1/chat/completions", json={}, headers={"Authorization": "Bearer client-1"})
    assert "auth_ok=True" in resp.text and len(read_jsonl(log)) == 1


def test_proxy_keeps_requests_that_ask_for_usage(proxy):
    url, log = proxy
    for body in ({"stream": True, "stream_options": {"include_usage": True}}, {"stream": False}, {}):
        httpx2.post(f"{url}/v1/chat/completions", json=body)
    assert [r["request"] for r in read_jsonl(log)] == [
        {"stream": True, "stream_options": {"include_usage": True}}, {"stream": False}, {}]
    assert not any("injected" in r for r in read_jsonl(log))


def test_proxy_reports_unreachable_upstream(tmp_path):
    port = free_port()
    log = tmp_path / "llm.jsonl"
    proc = subprocess.Popen([sys.executable, str(PROXY), "--upstream", f"http://127.0.0.1:{free_port()}",
                             "--port", str(port), "--log", str(log)])
    try:
        wait_for_port(port)
        resp = httpx2.post(f"http://127.0.0.1:{port}/v1/models", json={})
        assert resp.status_code == 502 and "unreachable" in resp.text
        assert read_jsonl(log)[0]["status"] == 502
    finally:
        proc.terminate()
        proc.wait()
