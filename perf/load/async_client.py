"""Streaming load generator with per-chunk timestamps.

Why this exists alongside ``vllm bench serve``: bench's ``--save-detailed``
emits index-aligned arrays with no request IDs, so its rows cannot be joined to
anything server-side. This client sets ``X-Request-Id`` on every request, which
is what makes request-level joins (and later OTel tracing) possible.

It records a timestamp for *every* streamed chunk, so ITL is measured rather
than inferred from a mean.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from dataclasses import dataclass, field

import httpx


@dataclass
class RequestRecord:
    request_id: str
    client_worker: int
    phase: str
    t_send_unix: float
    t_first_token_unix: float | None = None
    t_last_token_unix: float | None = None
    chunk_times: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    success: bool = False
    finish_reason: str | None = None
    http_status: int = 0
    error: str | None = None

    @property
    def ttft_s(self) -> float | None:
        if self.t_first_token_unix is None:
            return None
        return self.t_first_token_unix - self.t_send_unix

    @property
    def e2e_s(self) -> float | None:
        if self.t_last_token_unix is None:
            return None
        return self.t_last_token_unix - self.t_send_unix

    @property
    def itl_s(self) -> list[float]:
        """Per-gap inter-token latencies -- the distribution, not an average."""
        return [b - a for a, b in zip(self.chunk_times, self.chunk_times[1:])]

    @property
    def tpot_mean_s(self) -> float | None:
        """(e2e - ttft) / (output_tokens - 1). Our definition, version-stable.

        Undefined for <=1 output token; returns None rather than 0, because
        vLLM records 0 there and a 0 silently drags down any mean.
        """
        if self.e2e_s is None or self.ttft_s is None or self.output_tokens <= 1:
            return None
        return (self.e2e_s - self.ttft_s) / (self.output_tokens - 1)

    def to_row(self, run_id: str, loadgen: str = "builtin") -> dict:
        return {
            "run_id": run_id, "request_id": self.request_id, "phase": self.phase,
            "loadgen": loadgen, "client_worker": self.client_worker,
            "t_send_unix": self.t_send_unix,
            "t_first_token_unix": self.t_first_token_unix,
            "t_last_token_unix": self.t_last_token_unix,
            "ttft_s": self.ttft_s, "e2e_s": self.e2e_s,
            "tpot_mean_s": self.tpot_mean_s, "itl_s": self.itl_s,
            "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
            "success": self.success, "finish_reason": self.finish_reason,
            "http_status": self.http_status, "error": self.error,
        }


@dataclass
class WorkloadSpec:
    """Workload shape. ``request_rate=None`` means closed-loop at ``concurrency``."""

    n_requests: int = 64
    concurrency: int = 8
    request_rate: float | None = None      # open-loop Poisson arrivals, req/s
    input_len: int = 256
    output_len: int = 32
    input_len_jitter: float = 0.0          # fraction, e.g. 0.3 = +/-30%
    shared_prefix_len: int = 0             # >0 exercises the prefix cache
    seed: int = 1234
    model: str = "mock"


def _prompt(rng: random.Random, spec: WorkloadSpec) -> tuple[str, int]:
    n = spec.input_len
    if spec.input_len_jitter:
        lo = int(n * (1 - spec.input_len_jitter))
        hi = int(n * (1 + spec.input_len_jitter))
        n = rng.randint(max(1, lo), max(1, hi))
    prefix = " ".join(f"p{i}" for i in range(spec.shared_prefix_len))
    body = " ".join(f"w{rng.randrange(100000)}" for _ in range(max(1, n - spec.shared_prefix_len)))
    text = (prefix + " " + body).strip()
    return text, n


class LoadGenerator:
    """Drives requests at a given shape and returns per-request records."""

    def __init__(self, base_url: str, spec: WorkloadSpec, endpoint: str = "/v1/completions"):
        self.base_url = base_url.rstrip("/")
        self.spec = spec
        self.endpoint = endpoint
        self.records: list[RequestRecord] = []

    async def _one(self, client: httpx.AsyncClient, worker: int, phase: str,
                   rng: random.Random) -> RequestRecord:
        text, n_tokens = _prompt(rng, self.spec)
        rid = f"perf-{uuid.uuid4().hex[:12]}"
        rec = RequestRecord(request_id=rid, client_worker=worker, phase=phase,
                            t_send_unix=time.time(), prompt_tokens=n_tokens)
        payload = {"model": self.spec.model, "prompt": text,
                   "max_tokens": self.spec.output_len, "stream": True,
                   "_prompt_tokens": n_tokens}
        try:
            async with client.stream("POST", self.endpoint, json=payload,
                                     headers={"x-request-id": rid}) as resp:
                rec.http_status = resp.status_code
                if resp.status_code != 200:
                    rec.error = f"http {resp.status_code}"
                    await resp.aread()
                    return rec
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    blob = line[5:].strip()
                    if blob == "[DONE]":
                        break
                    now = time.time()
                    try:
                        chunk = json.loads(blob)
                    except ValueError:
                        continue
                    choice = (chunk.get("choices") or [{}])[0]
                    if choice.get("finish_reason"):
                        rec.finish_reason = choice["finish_reason"]
                        continue
                    if rec.t_first_token_unix is None:
                        rec.t_first_token_unix = now
                    rec.chunk_times.append(now)
                    rec.output_tokens += 1
                    rec.t_last_token_unix = now
                rec.success = rec.output_tokens > 0
        except Exception as exc:                      # noqa: BLE001 - recorded, not raised
            rec.error = f"{type(exc).__name__}: {exc}"
        return rec

    async def run(self, phase: str = "measure", n_requests: int | None = None) -> list[RequestRecord]:
        spec = self.spec
        total = n_requests if n_requests is not None else spec.n_requests
        rng = random.Random(spec.seed)
        sem = asyncio.Semaphore(spec.concurrency)
        out: list[RequestRecord] = []
        limits = httpx.Limits(max_connections=spec.concurrency + 8,
                              max_keepalive_connections=spec.concurrency + 8)

        async with httpx.AsyncClient(base_url=self.base_url, timeout=httpx.Timeout(300.0),
                                     limits=limits) as client:
            async def guarded(i: int) -> None:
                async with sem:
                    out.append(await self._one(client, i % spec.concurrency, phase, rng))

            tasks: list[asyncio.Task] = []
            for i in range(total):
                if spec.request_rate:                  # open loop: Poisson arrivals
                    await asyncio.sleep(rng.expovariate(spec.request_rate))
                tasks.append(asyncio.create_task(guarded(i)))
            await asyncio.gather(*tasks)

        out.sort(key=lambda r: r.t_send_unix)
        # accumulate across phases: warmup records must survive the measure run
        self.records.extend(out)
        return out
