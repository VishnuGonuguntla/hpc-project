"""Fake vLLM for slurm/test_jobs.py: /health, /v1/models, streamed chat and responses with usage, needs VLLM_API_KEY."""
import json, os, sys, asyncio, uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route
a = sys.argv; port = int(a[a.index("--port") + 1]); name = a[a.index("--served-model-name") + 1]
KEY = os.environ["VLLM_API_KEY"]
print("INFO GPU KV cache size: 203,504 tokens"); print("INFO Maximum concurrency for 32,768 tokens per request: 6.21x", flush=True)
def ok(r): return r.headers.get("authorization") == f"Bearer {KEY}"
async def health(r): return JSONResponse({})
async def models(r): return JSONResponse({"data": [{"id": name}]} if ok(r) else {"e": 1}, status_code=200 if ok(r) else 401)
async def chat(r):
    if not ok(r): return JSONResponse({}, status_code=401)
    body = await r.json(); n = len(json.dumps(body)) // 4
    async def gen():
        for w in ["Hel", "lo", " there"]:
            yield f"data: {json.dumps({'choices': [{'delta': {'content': w}, 'finish_reason': None}]})}\n\n"; await asyncio.sleep(0.05)
        yield f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
        if (body.get('stream_options') or {}).get('include_usage'):
            yield f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': n, 'completion_tokens': 3, 'prompt_tokens_details': {'cached_tokens': n // 2}}})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
async def responses(r):  # OpenAI Responses API, as Codex uses it
    if not ok(r): return JSONResponse({}, status_code=401)
    body = await r.json(); n = len(json.dumps(body)) // 4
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
        yield ev("response.completed", response=resp | {"status": "completed", "output": [item], "usage": {
            "input_tokens": n, "output_tokens": 3, "total_tokens": n + 3,
            "input_tokens_details": {"cached_tokens": n // 2}, "output_tokens_details": {"reasoning_tokens": 0}}})
    return StreamingResponse(gen(), media_type="text/event-stream")
uvicorn.run(Starlette(routes=[Route("/health", health), Route("/v1/models", models),
    Route("/v1/chat/completions", chat, methods=["POST"]), Route("/v1/responses", responses, methods=["POST"])]),
    host="127.0.0.1", port=port, log_level="warning")
