"""Fake vLLM for slurm/test_jobs.py: /health, /v1/models, streamed chat and responses with usage (need
VLLM_API_KEY), and a /metrics with the metrics perf_stack requires, counting the requests served."""
import json, os, sys, asyncio, time, uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Route
a = sys.argv; port = int(a[a.index("--port") + 1]); name = a[a.index("--served-model-name") + 1]
KEY = os.environ["VLLM_API_KEY"]
print("INFO GPU KV cache size: 203,504 tokens"); print("INFO Maximum concurrency for 32,768 tokens per request: 6.21x", flush=True)
def ok(r): return r.headers.get("authorization") == f"Bearer {KEY}"
served = {"n": 0, "prompt": 0, "e2e": 0.0}
def done(n, t0): served.update(n=served["n"] + 1, prompt=served["prompt"] + n, e2e=served["e2e"] + time.time() - t0)
async def metrics(r):
    m, n, lab = "vllm:", served["n"], f'model_name="{name}"'
    out = [f"# TYPE {m}{g} gauge\n{m}{g}{{{lab}}} 0" for g in ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")]
    out += [f"# TYPE {m}prompt_tokens_total counter\n{m}prompt_tokens_total{{{lab}}} {served['prompt']}",
            f"# TYPE {m}generation_tokens_total counter\n{m}generation_tokens_total{{{lab}}} {3 * n}",
            f'# TYPE {m}request_success_total counter\n{m}request_success_total{{finished_reason="stop",{lab}}} {n}']
    for h, total in (("time_to_first_token_seconds", 0.05 * n), ("e2e_request_latency_seconds", served["e2e"])):
        out += [f"# TYPE {m}{h} histogram", f'{m}{h}_bucket{{le="1.0",{lab}}} {n}', f'{m}{h}_bucket{{le="+Inf",{lab}}} {n}',
                f"{m}{h}_sum{{{lab}}} {total}", f"{m}{h}_count{{{lab}}} {n}"]
    return PlainTextResponse("\n".join(out) + "\n")
async def health(r): return JSONResponse({})
async def models(r): return JSONResponse({"data": [{"id": name}]} if ok(r) else {"e": 1}, status_code=200 if ok(r) else 401)
async def chat(r):
    if not ok(r): return JSONResponse({}, status_code=401)
    body = await r.json(); n = len(json.dumps(body)) // 4; t0 = time.time()
    async def gen():
        for w in ["Hel", "lo", " there"]:
            yield f"data: {json.dumps({'choices': [{'delta': {'content': w}, 'finish_reason': None}]})}\n\n"; await asyncio.sleep(0.05)
        done(n, t0)
        yield f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
        if (body.get('stream_options') or {}).get('include_usage'):
            yield f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': n, 'completion_tokens': 3, 'prompt_tokens_details': {'cached_tokens': n // 2}}})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
async def responses(r):  # OpenAI Responses API, as Codex uses it
    if not ok(r): return JSONResponse({}, status_code=401)
    body = await r.json(); n = len(json.dumps(body)) // 4; t0 = time.time()
    ev = lambda t, **k: f"event: {t}\ndata: {json.dumps({'type': t, **k})}\n\n"
    resp = {"id": "resp_1", "object": "response", "status": "in_progress", "model": name, "output": []}
    item = {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "Hello there", "annotations": []}]}
    async def gen():
        yield ev("response.created", response=resp)
        yield ev("response.output_item.added", output_index=0, item=item | {"status": "in_progress", "content": []})
        for w in ["Hel", "lo", " there"]:
            yield ev("response.output_text.delta", item_id="msg_1", output_index=0, content_index=0, delta=w)
            await asyncio.sleep(0.05)
        yield ev("response.output_item.done", output_index=0, item=item)
        done(n, t0)
        yield ev("response.completed", response=resp | {"status": "completed", "output": [item], "usage": {
            "input_tokens": n, "output_tokens": 3, "total_tokens": n + 3,
            "input_tokens_details": {"cached_tokens": n // 2}, "output_tokens_details": {"reasoning_tokens": 0}}})
    return StreamingResponse(gen(), media_type="text/event-stream")
uvicorn.run(Starlette(routes=[Route("/health", health), Route("/v1/models", models), Route("/metrics", metrics),
    Route("/v1/chat/completions", chat, methods=["POST"]), Route("/v1/responses", responses, methods=["POST"])]),
    host="127.0.0.1", port=port, log_level="warning")
