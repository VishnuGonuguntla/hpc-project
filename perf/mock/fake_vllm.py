"""A fake vLLM server good enough to verify the whole collection path without a GPU.

It is not a stub: it runs a real (if simplified) continuous-batching scheduler --
admission queue, ``max_num_seqs`` batch limit, paged KV blocks with preemption
under pressure, and a prefix cache -- then serves SSE streams from it and exposes
a ``/metrics`` whose cumulative histograms are *consistent with the streams it
actually served*.

It also writes its own ground truth to ``/ground_truth``, so Stage-1 tests can
assert that what the harness measured matches what the server knows it did.

Caveat, stated plainly: a ``/metrics`` written here will agree with a parser
written here. This proves the plumbing, not the metric names. Only Stage 2 (real
vLLM on CPU in Docker) can do that.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from dataclasses import dataclass, field

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Route

from perf.collectors import registry as R

# Bucket edges in the spirit of vLLM's own: fine near zero, coarse in the tail.
LATENCY_BUCKETS = [0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5,
                   0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, math.inf]
TOKEN_BUCKETS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, math.inf]


class Histogram:
    """Cumulative histogram, exactly as Prometheus exposes one."""

    def __init__(self, name: str, edges: list[float]):
        self.name, self.edges = name, list(edges)
        self.counts = {le: 0.0 for le in self.edges}   # cumulative
        self.sum = 0.0
        self.count = 0.0

    def observe(self, value: float) -> None:
        self.sum += value
        self.count += 1
        for le in self.edges:
            if value <= le:
                self.counts[le] += 1

    def render(self, model: str) -> list[str]:
        out = [f"# TYPE {self.name} histogram"]
        for le in self.edges:
            tag = "+Inf" if math.isinf(le) else repr(le)
            out.append(f'{self.name}_bucket{{le="{tag}",model_name="{model}"}} {self.counts[le]}')
        out.append(f'{self.name}_sum{{model_name="{model}"}} {self.sum}')
        out.append(f'{self.name}_count{{model_name="{model}"}} {self.count}')
        return out


@dataclass
class Req:
    rid: str
    prompt_tokens: int
    max_tokens: int
    t_arrive: float
    cached_prefix: int = 0
    prefill_left: int = 0
    produced: int = 0
    t_scheduled: float | None = None
    t_first_token: float | None = None
    t_prefill_done: float | None = None
    t_done: float | None = None
    preemptions: int = 0
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)


@dataclass
class EngineConfig:
    model: str = "mock/Qwen3-8B"
    max_num_seqs: int = 16             # batch limit
    kv_blocks: int = 2048              # total paged KV blocks
    block_size: int = 16
    step_s: float = 0.012              # one decode step for the whole batch
    prefill_tokens_per_step: int = 2048
    enable_prefix_caching: bool = True
    prefix_hit_rate: float = 0.35
    seed: int = 7


class Engine:
    """Continuous batching: admit while KV allows, decode one token per step."""

    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.waiting: list[Req] = []
        self.running: list[Req] = []
        self.blocks_used = 0
        self.t_start = time.time()

        # counters
        self.prompt_tokens = 0.0
        self.generation_tokens = 0.0
        self.success: dict[str, float] = {"stop": 0.0, "length": 0.0, "abort": 0.0}
        self.prefix_queries = 0.0
        self.prefix_hits = 0.0
        self.preemptions = 0.0

        # histograms
        self.h = {
            R.TTFT: Histogram(R.TTFT, LATENCY_BUCKETS),
            R.E2E: Histogram(R.E2E, LATENCY_BUCKETS),
            R.ITL: Histogram(R.ITL, LATENCY_BUCKETS),
            R.TPOT: Histogram(R.TPOT, LATENCY_BUCKETS),
            R.QUEUE_TIME: Histogram(R.QUEUE_TIME, LATENCY_BUCKETS),
            R.PREFILL_TIME: Histogram(R.PREFILL_TIME, LATENCY_BUCKETS),
            R.DECODE_TIME: Histogram(R.DECODE_TIME, LATENCY_BUCKETS),
            R.REQ_PROMPT_TOKENS: Histogram(R.REQ_PROMPT_TOKENS, TOKEN_BUCKETS),
            R.REQ_GENERATION_TOKENS: Histogram(R.REQ_GENERATION_TOKENS, TOKEN_BUCKETS),
        }
        self.ground_truth: list[dict] = []

    # --- KV accounting ------------------------------------------------------
    def _blocks_for(self, req: Req) -> int:
        tokens = req.prompt_tokens - req.cached_prefix + req.produced
        return max(1, -(-tokens // self.cfg.block_size))

    @property
    def kv_usage(self) -> float:
        return min(1.0, self.blocks_used / self.cfg.kv_blocks)

    # --- admission ----------------------------------------------------------
    def submit(self, req: Req) -> None:
        self.prefix_queries += 1
        if self.cfg.enable_prefix_caching and self.rng.random() < self.cfg.prefix_hit_rate:
            self.prefix_hits += 1
            req.cached_prefix = int(req.prompt_tokens * self.rng.uniform(0.3, 0.9))
        req.prefill_left = req.prompt_tokens - req.cached_prefix
        self.waiting.append(req)

    def _try_admit(self) -> None:
        while self.waiting and len(self.running) < self.cfg.max_num_seqs:
            req = self.waiting[0]
            need = self._blocks_for(req)
            if self.blocks_used + need > self.cfg.kv_blocks:
                break
            self.waiting.pop(0)
            self.blocks_used += need
            req.t_scheduled = req.t_scheduled or time.time()
            self.running.append(req)

    def _preempt_if_needed(self) -> None:
        """Under KV pressure, evict the newest running request; its prefill restarts."""
        while self.blocks_used > self.cfg.kv_blocks and len(self.running) > 1:
            victim = self.running.pop()
            self.blocks_used -= self._blocks_for(victim)
            victim.prefill_left = victim.prompt_tokens - victim.cached_prefix
            victim.produced = 0
            victim.preemptions += 1
            self.preemptions += 1
            self.waiting.insert(0, victim)

    # --- the step loop ------------------------------------------------------
    async def run(self) -> None:
        while True:
            self._try_admit()
            now = time.time()
            budget = self.cfg.prefill_tokens_per_step

            for req in list(self.running):
                if req.prefill_left > 0:                       # prefill phase
                    take = min(req.prefill_left, budget)
                    req.prefill_left -= take
                    budget -= take
                    if req.prefill_left <= 0:
                        req.t_prefill_done = now
                        self.prompt_tokens += req.prompt_tokens - req.cached_prefix
                    continue

                req.produced += 1                              # decode phase
                self.generation_tokens += 1
                self.blocks_used += 0 if req.produced % self.cfg.block_size else 1
                if req.t_first_token is None:
                    req.t_first_token = now
                    self.h[R.TTFT].observe(now - req.t_arrive)
                    self.h[R.QUEUE_TIME].observe((req.t_scheduled or now) - req.t_arrive)
                    self.h[R.PREFILL_TIME].observe(
                        (req.t_prefill_done or now) - (req.t_scheduled or now))
                req.queue.put_nowait(("token", req.produced))

                if req.produced >= req.max_tokens:
                    self._finish(req, "length" if req.produced >= req.max_tokens else "stop", now)

            self._preempt_if_needed()
            await asyncio.sleep(self.cfg.step_s)

    def _finish(self, req: Req, reason: str, now: float) -> None:
        req.t_done = now
        self.running.remove(req)
        self.blocks_used = max(0, self.blocks_used - self._blocks_for(req))
        self.success[reason] += 1

        e2e = now - req.t_arrive
        ttft = (req.t_first_token or now) - req.t_arrive
        self.h[R.E2E].observe(e2e)
        self.h[R.DECODE_TIME].observe(now - (req.t_prefill_done or now))
        self.h[R.REQ_PROMPT_TOKENS].observe(req.prompt_tokens)
        self.h[R.REQ_GENERATION_TOKENS].observe(req.produced)
        if req.produced > 1:
            tpot = (e2e - ttft) / (req.produced - 1)
            self.h[R.TPOT].observe(tpot)
            for _ in range(req.produced - 1):
                self.h[R.ITL].observe(tpot)
        self.ground_truth.append({
            "request_id": req.rid, "prompt_tokens": req.prompt_tokens,
            "output_tokens": req.produced, "ttft_s": ttft, "e2e_s": e2e,
            "preemptions": req.preemptions, "cached_prefix": req.cached_prefix,
            "finish_reason": reason,
        })
        req.queue.put_nowait(("done", reason))

    # --- /metrics -----------------------------------------------------------
    def render_metrics(self) -> str:
        m, cfg = self.cfg.model, self.cfg
        L = [
            f"# TYPE {R.NUM_RUNNING} gauge",
            f'{R.NUM_RUNNING}{{model_name="{m}"}} {len(self.running)}',
            f"# TYPE {R.NUM_WAITING} gauge",
            f'{R.NUM_WAITING}{{model_name="{m}"}} {len(self.waiting)}',
            f"# TYPE {R.KV_CACHE_USAGE} gauge",
            f'{R.KV_CACHE_USAGE}{{model_name="{m}"}} {self.kv_usage:.6f}',
            f"# TYPE {R.PROMPT_TOKENS} counter",
            f'{R.PROMPT_TOKENS}{{model_name="{m}"}} {self.prompt_tokens}',
            f"# TYPE {R.GENERATION_TOKENS} counter",
            f'{R.GENERATION_TOKENS}{{model_name="{m}"}} {self.generation_tokens}',
            f"# TYPE {R.REQUEST_SUCCESS} counter",
        ]
        for reason, v in self.success.items():
            L.append(f'{R.REQUEST_SUCCESS}{{finished_reason="{reason}",model_name="{m}"}} {v}')
        L += [
            f"# TYPE {R.PREFIX_CACHE_QUERIES} counter",
            f'{R.PREFIX_CACHE_QUERIES}{{model_name="{m}"}} {self.prefix_queries}',
            f"# TYPE {R.PREFIX_CACHE_HITS} counter",
            f'{R.PREFIX_CACHE_HITS}{{model_name="{m}"}} {self.prefix_hits}',
            f"# TYPE {R.CACHE_CONFIG_INFO} gauge",
            f'{R.CACHE_CONFIG_INFO}{{block_size="{cfg.block_size}",'
            f'enable_prefix_caching="{cfg.enable_prefix_caching}",'
            f'gpu_memory_utilization="0.9",num_gpu_blocks="{cfg.kv_blocks}"}} 1.0',
        ]
        for hist in self.h.values():
            L += hist.render(m)
        return "\n".join(L) + "\n"


def make_app(cfg: EngineConfig) -> Starlette:
    engine = Engine(cfg)
    counter = {"n": 0}

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app):
        task = asyncio.get_running_loop().create_task(engine.run())
        try:
            yield
        finally:
            task.cancel()

    async def metrics(_: Request) -> PlainTextResponse:
        return PlainTextResponse(engine.render_metrics(), media_type="text/plain; version=0.0.4")

    async def version(_: Request) -> JSONResponse:
        return JSONResponse({"version": "mock-0.0.0"})

    async def ground_truth(_: Request) -> JSONResponse:
        return JSONResponse({
            "requests": engine.ground_truth,
            "preemptions": engine.preemptions,
            "prefix_hit_rate": (engine.prefix_hits / engine.prefix_queries
                                if engine.prefix_queries else None),
            "config": vars(cfg),
        })

    async def completions(request: Request) -> StreamingResponse:
        body = await request.json()
        counter["n"] += 1
        rid = request.headers.get("x-request-id") or f"mock-{counter['n']}"
        prompt = body.get("prompt") or ""
        prompt_tokens = body.get("_prompt_tokens") or max(1, len(str(prompt).split()))
        req = Req(rid=rid, prompt_tokens=int(prompt_tokens),
                  max_tokens=int(body.get("max_tokens", 64)), t_arrive=time.time())
        engine.submit(req)

        async def sse():
            while True:
                kind, payload = await req.queue.get()
                if kind == "done":
                    yield (f'data: {json.dumps({"id": rid, "choices": [{"text": "", "index": 0, "finish_reason": payload}]})}\n\n').encode()
                    yield b"data: [DONE]\n\n"
                    return
                chunk = {"id": rid, "object": "text_completion",
                         "choices": [{"text": f" t{payload}", "index": 0, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"x-request-id": rid})

    return Starlette(
        lifespan=lifespan,
        routes=[
            Route("/metrics", metrics),
            Route("/version", version),
            Route("/ground_truth", ground_truth),
            Route("/v1/completions", completions, methods=["POST"]),
        ],
    )


def main() -> None:
    import uvicorn
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--max-num-seqs", type=int, default=EngineConfig.max_num_seqs)
    p.add_argument("--kv-blocks", type=int, default=EngineConfig.kv_blocks)
    p.add_argument("--step-s", type=float, default=EngineConfig.step_s)
    p.add_argument("--prefix-hit-rate", type=float, default=EngineConfig.prefix_hit_rate)
    p.add_argument("--seed", type=int, default=EngineConfig.seed)
    a = p.parse_args()
    cfg = EngineConfig(max_num_seqs=a.max_num_seqs, kv_blocks=a.kv_blocks, step_s=a.step_s,
                       prefix_hit_rate=a.prefix_hit_rate, seed=a.seed)
    uvicorn.run(make_app(cfg), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
