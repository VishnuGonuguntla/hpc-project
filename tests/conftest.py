import asyncio
import socket
import threading
import time

import pytest
import uvicorn

from perf.mock.fake_vllm import EngineConfig, make_app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MockServer:
    """The fake vLLM server in a background thread, with a real event loop."""

    def __init__(self, **cfg):
        self.cfg = EngineConfig(**cfg)
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> "MockServer":
        config = uvicorn.Config(make_app(self.cfg), host="127.0.0.1", port=self.port,
                                log_level="error")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        deadline = time.time() + 20
        while time.time() < deadline:
            if getattr(self._server, "started", False):
                return self
            time.sleep(0.05)
        raise RuntimeError("mock server did not start")

    def stop(self) -> None:
        if self._server:
            self._server.should_exit = True
        if self._thread:
            self._thread.join(timeout=10)


@pytest.fixture
def mock_server():
    s = MockServer(max_num_seqs=16, kv_blocks=4096, step_s=0.006).start()
    try:
        yield s
    finally:
        s.stop()


@pytest.fixture
def run_spec(mock_server, tmp_path):
    from perf.config import CollectSpec, RunSpec, ServerSpec, WorkloadProfile
    return RunSpec(
        server=ServerSpec(name="mock", base_url=mock_server.base_url,
                          model="mock/Qwen3-8B", max_num_seqs=16),
        workload=WorkloadProfile(name="test", n_requests=48, warmup_requests=6,
                                 concurrency=8, input_len=256, output_len=16),
        collect=CollectSpec(metrics_interval_s=0.1, gpu_interval_s=0.05,
                            gpu_backend="synthetic", synthetic_gpus=2),
        runs_root=str(tmp_path / "runs"),
    )
