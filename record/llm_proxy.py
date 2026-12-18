"""Record every request between a harness and a model server, streaming responses through unbuffered.

The harness uses http://127.0.0.1:<port> as its model URL; any path is forwarded, so OpenAI- and
Anthropic-style APIs both work:
    python llm_proxy.py --upstream http://127.0.0.1:11434 --port 8400 --log runs/<date>/<run>/llm.jsonl

One line per request in the log: timings (t_start, t_first_byte, t_end), method, path, status,
request headers (secrets removed) and body, the raw response text, and `chunks`: one
[seconds since t_start, end offset in the response's UTF-8 bytes] per received chunk, so the
arrival time of every streamed event (TTFT, ITL) can be computed later. Nothing else is
interpreted here; tokens and turns are extracted later by analyze.py.

One change to requests: a streamed JSON request without `stream_options.include_usage` gets it
set to true, so the response carries token counts; the record then lists it in `injected`.

If UPSTREAM_API_KEY is set, the client's credentials are replaced by `Authorization: Bearer <key>`,
so only the proxy can reach a model server started with that key (vLLM --api-key). The key comes
from the environment, never the command line, and is never logged.

If CLIENT_API_KEY is set, requests without `Authorization: Bearer <that key>` get a 401 and are not
logged, so other users of a shared node cannot use the model or add lines to the log.
"""
import argparse
import json
import os
import secrets
import time
from pathlib import Path

import httpx2
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

SECRET_HEADERS = {"authorization", "proxy-authorization", "x-api-key", "cookie"}
# shortcut: accept-encoding is dropped so responses come back uncompressed and stay readable in the
# log; upgrade if an upstream ever needs compression
NOT_FORWARDED = {"host", "content-length", "transfer-encoding", "connection", "accept-encoding"}
NOT_RETURNED = {"content-length", "transfer-encoding", "connection"}
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]


def _body(raw: bytes):
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode(errors="replace")


def with_usage(raw: bytes) -> bytes | None:
    """The request body with stream_options.include_usage = true, or None if unchanged."""
    try:
        body = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(body, dict) or body.get("stream") is not True:
        return None
    opts = body.get("stream_options")
    if isinstance(opts, dict) and opts.get("include_usage") is True:
        return None
    body["stream_options"] = (opts if isinstance(opts, dict) else {}) | {"include_usage": True}
    return json.dumps(body).encode()


def make_app(upstream: str, log_path: str, upstream_key: str | None = None,
             client_key: str | None = None) -> Starlette:
    client = httpx2.AsyncClient(base_url=upstream, timeout=None)  # generations can take minutes
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a")

    def write(record):
        log.write(json.dumps(record) + "\n")
        log.flush()

    async def proxy(request: Request):
        sent = request.headers.get("authorization", "")
        if client_key and not secrets.compare_digest(sent.encode(), f"Bearer {client_key}".encode()):
            return JSONResponse({"error": "llm_proxy: wrong or missing client key"}, status_code=401)
        record = {"t_start": time.time(), "method": request.method, "path": request.url.path,
                  "query": request.url.query}
        raw = await request.body()
        if request.url.path.endswith("/completions") and (changed := with_usage(raw)):
            raw = changed  # the record keeps what the engine got
            record["injected"] = ["stream_options.include_usage"]
        record["request_headers"] = {k: v for k, v in request.headers.items()
                                     if k not in SECRET_HEADERS | NOT_FORWARDED}
        record["request"] = _body(raw)
        headers = {k: v for k, v in request.headers.items() if k not in NOT_FORWARDED}
        if upstream_key:
            headers = {k: v for k, v in headers.items() if k not in SECRET_HEADERS}
            headers["authorization"] = f"Bearer {upstream_key}"
        upstream_req = client.build_request(
            request.method, request.url.path, params=request.query_params, content=raw,
            headers=headers)
        try:
            resp = await client.send(upstream_req, stream=True)
        except httpx2.HTTPError as e:
            write(record | {"t_end": time.time(), "status": 502, "error": repr(e)})
            return JSONResponse({"error": f"llm_proxy: upstream unreachable: {e!r}"}, status_code=502)
        record["status"] = resp.status_code

        async def stream():
            chunks, marks, size = [], [], 0
            try:
                async for chunk in resp.aiter_raw():
                    now = time.time()
                    if not chunks:
                        record["t_first_byte"] = now
                    chunks.append(chunk)
                    size += len(chunk)
                    marks.append([round(now - record["t_start"], 6), size])
                    yield chunk
            except httpx2.HTTPError as e:
                record["error"] = repr(e)
            finally:  # write first: a client that disconnects can cancel the aclose
                write(record | {"t_end": time.time(), "chunks": marks,
                                "response": b"".join(chunks).decode(errors="replace")})
                await resp.aclose()

        headers = {k: v for k, v in resp.headers.items() if k.lower() not in NOT_RETURNED}
        return StreamingResponse(stream(), status_code=resp.status_code, headers=headers)

    return Starlette(routes=[Route("/{path:path}", proxy, methods=METHODS)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", required=True, help="model server URL, e.g. http://127.0.0.1:11434")
    parser.add_argument("--port", type=int, default=8400)
    parser.add_argument("--log", required=True, help="JSONL file to append records to")
    args = parser.parse_args()
    app = make_app(args.upstream, args.log, os.environ.get("UPSTREAM_API_KEY"), os.environ.get("CLIENT_API_KEY"))
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
