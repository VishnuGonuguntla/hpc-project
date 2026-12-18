"""Turn run folders into two tables for DuckDB: one row per model request, one row per run.

    uv run python record/analyze.py results/        # writes results/requests.parquet, results/runs.parquet

Reads <run>/llm.jsonl (from llm_proxy.py) and <run>/manifest.json of every folder below the given
directory. Column names follow perf_stack's REQUESTS schema (perf/ingest/schema.py) where they
overlap. Understands OpenAI chat/completions and responses streams; other APIs get timings only.

Cache columns per request:
  cached_tokens          prompt tokens the engine took from its prefix cache (realized reuse;
                         vLLM needs --enable-prompt-tokens-details)
  reuse_possible_tokens  estimate of the prompt tokens shared with an earlier request of the same
                         run (possible reuse): longest common prefix of the serialized request
                         (tools, instructions, messages) in characters, scaled to prompt_tokens
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def events(rec):
    """[(seconds since t_start or None, event JSON)] of a response; a non-streamed one is one event."""
    text = rec.get("response") or ""
    if not text.lstrip().startswith(("data:", "event:")):
        try:
            return [(None, json.loads(text))]
        except ValueError:
            return []
    # shortcut: offsets drift if the proxy had to replace invalid UTF-8; then times are approximate
    raw, marks = text.encode(), rec.get("chunks") or []
    out, start, k = [], 0, 0
    for block in raw.split(b"\n\n"):
        end, start = start + len(block), start + len(block) + 2
        data = [line[5:].strip() for line in block.split(b"\n") if line.startswith(b"data:")]
        if not data or data[0] == b"[DONE]":
            continue
        while k < len(marks) and marks[k][1] < end:  # the chunk that completed this event
            k += 1
        try:
            out.append((marks[k][0] if k < len(marks) else None, json.loads(b"\n".join(data))))
        except ValueError:
            pass
    return out


def has_token(ev):
    """Does this streamed event carry generated output (text, reasoning or a tool call)?"""
    for c in ev.get("choices") or []:
        d = c.get("delta") or {}
        if c.get("text") or any(d.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls")):
            return True
    return str(ev.get("type", "")).endswith(".delta")


def summary(evs):
    """usage dict, finish reason and number of tool calls over all events of one response."""
    usage, finish, calls = {}, None, 0
    for _, ev in evs:
        usage = ev.get("usage") or (ev.get("response") or {}).get("usage") or usage
        for c in ev.get("choices") or []:
            finish = c.get("finish_reason") or finish
            calls += len((c.get("message") or {}).get("tool_calls") or [])
            calls += sum(1 for t in (c.get("delta") or {}).get("tool_calls") or [] if t.get("id"))
        if ev.get("type") == "response.output_item.added" and (ev.get("item") or {}).get("type") == "function_call":
            calls += 1
        if ev.get("type") in ("response.completed", "response.incomplete", "response.failed"):
            finish = ev["response"].get("status")
    return usage, finish, calls


def prompt_text(req):
    """The request as the engine sees it, in order: tools, instructions, conversation."""
    if not isinstance(req, dict):
        return ""
    return json.dumps([req.get("tools"), req.get("instructions"), req.get("messages", req.get("input"))])


def common_prefix(a, b):
    """Length of the common prefix of two strings (binary search on C-speed slice compares)."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def request_rows(run_id, records):
    rows, seen = [], []
    for i, rec in enumerate(sorted(records, key=lambda r: r["t_start"])):
        evs = events(rec)
        usage, finish, calls = summary(evs)
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
        output = usage.get("completion_tokens", usage.get("output_tokens"))
        times = [t for t, ev in evs if t is not None and has_token(ev)]
        t0, req = rec["t_start"], rec.get("request")
        text = prompt_text(req)
        shared = max((common_prefix(text, s) for s in seen), default=0)
        seen.append(text)
        rows.append({
            "run_id": run_id, "request_id": f"{run_id}/{i}", "seq": i, "path": rec.get("path"),
            "http_status": rec.get("status"), "success": rec.get("status") == 200 and "error" not in rec,
            "error": rec.get("error"), "stream": isinstance(req, dict) and req.get("stream") is True,
            "t_send_unix": t0, "t_end_unix": rec.get("t_end"),
            "t_first_token_unix": t0 + times[0] if times else None,
            "t_last_token_unix": t0 + times[-1] if times else None,
            "ttft_s": times[0] if times else None,
            "e2e_s": rec["t_end"] - t0 if rec.get("t_end") else None,
            "tpot_mean_s": (times[-1] - times[0]) / (output - 1) if times and output and output > 1 else None,
            "itl_s": [b - a for a, b in zip(times, times[1:])],
            "prompt_tokens": prompt, "output_tokens": output, "cached_tokens": details.get("cached_tokens"),
            "reuse_possible_tokens": round(prompt * shared / len(text)) if prompt and text else None,
            "finish_reason": finish, "tool_calls": calls,
            "messages": len(req.get("messages") or req.get("input") or []) if isinstance(req, dict) else None,
            "injected": ",".join(rec.get("injected", [])) or None,
        })
    return rows


def busy_seconds(intervals):
    """Length of the union of [start, end] intervals: time with at least one request in flight."""
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            total += (cur_e - cur_s) if cur_e is not None else 0
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + ((cur_e - cur_s) if cur_e is not None else 0)


def run_row(manifest, req):
    row = dict(manifest)
    if req.empty:
        return row
    q = lambda col, p: req[col].quantile(p) if req[col].notna().any() else None
    itl = pd.Series([x for xs in req["itl_s"] for x in xs], dtype=float)
    total = lambda col: req[col].sum(min_count=1)  # null, not 0, when the engine never reported it
    prompt, cached = total("prompt_tokens"), total("cached_tokens")
    wall = req["t_end_unix"].max() - req["t_send_unix"].min()
    model = busy_seconds(zip(req["t_send_unix"], req["t_end_unix"]))
    row.update({
        "requests": len(req), "failed_requests": int((~req["success"]).sum()),
        "prompt_tokens": prompt, "output_tokens": total("output_tokens"), "cached_tokens": cached,
        "cache_hit": cached / prompt if prompt else None,
        "reuse_possible": total("reuse_possible_tokens") / prompt if prompt else None,
        "context_max": req["prompt_tokens"].max(), "tool_calls": int(req["tool_calls"].sum()),
        "finish_length": int((req["finish_reason"] == "length").sum()),
        "wall_s": wall, "model_s": model, "outside_model_s": wall - model,
        "ttft_p50_s": q("ttft_s", 0.5), "ttft_p95_s": q("ttft_s", 0.95),
        "itl_p50_s": itl.quantile(0.5) if len(itl) else None,
        "itl_p99_s": itl.quantile(0.99) if len(itl) else None,
    })
    return row


def analyze(root):
    req_frames, runs = [], []
    for run in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        mpath, lpath = run / "manifest.json", run / "llm.jsonl"
        if not mpath.exists() and not lpath.exists():
            continue
        manifest = json.loads(mpath.read_text()) if mpath.exists() else {"run_id": run.name}
        records = [json.loads(line) for line in lpath.read_text().splitlines()] if lpath.exists() else []
        req = pd.DataFrame(request_rows(manifest.get("run_id", run.name), records))
        req_frames.append(req)
        runs.append(run_row(manifest, req))
    return (pd.concat(req_frames, ignore_index=True) if req_frames else pd.DataFrame()), pd.DataFrame(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", help="folder that holds run folders, e.g. results/")
    parser.add_argument("--out", help="where to write the two tables (default: root)")
    args = parser.parse_args()
    requests, runs = analyze(args.root)
    out = Path(args.out or args.root)
    requests.to_parquet(out / "requests.parquet", index=False)
    runs.to_parquet(out / "runs.parquet", index=False)
    print(f"{len(runs)} runs, {len(requests)} requests -> {out}/runs.parquet, {out}/requests.parquet")
    cols = [c for c in ("run_id", "mode", "status", "passed", "requests", "prompt_tokens", "output_tokens",
                        "cached_tokens", "reuse_possible", "context_max", "model_s", "outside_model_s") if c in runs]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(runs[cols].to_string(index=False))


if __name__ == "__main__":
    main()
