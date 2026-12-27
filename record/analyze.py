"""Turn run folders into two tables for DuckDB: one row per model request, one row per run.

    uv run --extra analysis python record/analyze.py results/   # -> results/requests.parquet, runs.parquet

Reads <run>/llm.jsonl (from llm_proxy.py) and <run>/manifest.json of every folder below the given
directory. Column names follow perf_stack's REQUESTS schema (perf/ingest/schema.py) where they
overlap. Understands OpenAI chat/completions and responses streams; other APIs get timings only.

Prompt tokens are rebuilt like vLLM does it: the model's chat template and tokenizer (Hugging Face,
at the manifest's model revision; needs the `analysis` extra and, the first time, internet). Without
them the token columns stay null. template_tokens == prompt_tokens checks the rebuild.

Cache columns per request:
  cached_tokens         prompt tokens the engine took from its prefix cache (realized reuse;
                        vLLM needs --enable-prompt-tokens-details)
  shared_prefix_tokens  longest token prefix shared with any earlier prompt sent to the same engine
                        (same serve_run, so across agents too). cached > shared: the engine also
                        reused generated tokens; cached < shared: the cache had evicted it
  kept_prev_tokens      tokens kept from the previous prompt of the same run; history_rewrite is
                        true when the agent or the chat template changed earlier context (e.g.
                        Qwen3 drops old reasoning at a new user message), so the cache misses after it

Engine and GPU columns come from perf_stack's tables (<engine run>/<perf_run>/, see docs/pipeline.md):
  requests: kv_usage_at_send, running_at_send, waiting_at_send   (engine state when the request left)
  every run with requests: gpu_energy_j over its requests' span (a shared GPU: overlapping agent
                        runs each count all of it)
  engine runs (agent, batch, serve): perf_* from perf's summary.json; kv_usage_max, running_max,
                        waiting_max, preemptions, engine_prefix_hit, engine_flops, engine_read_bytes
"""
import argparse
import json
from pathlib import Path

import numpy as np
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
    """usage dict, finish reason and the tool calls ("name args") over all events of one response."""
    usage, finish, calls = {}, None, {}  # calls: key -> [name, arguments]
    for _, ev in evs:
        usage = ev.get("usage") or (ev.get("response") or {}).get("usage") or usage
        for c in ev.get("choices") or []:
            finish = c.get("finish_reason") or finish
            for j, t in enumerate((c.get("message") or {}).get("tool_calls") or []):
                f = t.get("function") or {}
                calls[("m", j)] = [f.get("name"), f.get("arguments")]
            for t in (c.get("delta") or {}).get("tool_calls") or []:  # streamed in pieces, by index
                call = calls.setdefault(("d", t.get("index", 0)), ["", ""])
                call[0] += (t.get("function") or {}).get("name") or ""
                call[1] += (t.get("function") or {}).get("arguments") or ""
        item = ev.get("item") or {}
        if ev.get("type") == "response.output_item.done" and item.get("type") == "function_call":
            calls[("r", item.get("id"))] = [item.get("name"), item.get("arguments")]
        if ev.get("type") in ("response.completed", "response.incomplete", "response.failed"):
            finish = ev["response"].get("status")
    return usage, finish, [f"{n} {a if isinstance(a, str) else json.dumps(a)}" for n, a in calls.values()]


def chat_messages(req):
    """The request's messages as vLLM hands them to the chat template."""
    out = []
    for m in req.get("messages") or []:
        m = dict(m)
        if m.get("role") == "developer":  # OpenAI's newer name for system; Qwen's template knows only system
            m["role"] = "system"
        if isinstance(m.get("content"), list):
            m["content"] = "".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")
        calls = []
        for t in m.get("tool_calls") or []:
            f = dict(t.get("function") or {})
            if isinstance(f.get("arguments"), str):
                try:
                    f["arguments"] = json.loads(f["arguments"])
                except ValueError:
                    pass
            calls.append(t | {"function": f})
        if calls:
            m["tool_calls"] = calls
        out.append(m)
    return out


def hf_tokenizer(model, revision):
    """prompt -> token ids with the model's chat template, or None if transformers or the files are missing."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model, revision=revision or None)
    except Exception as e:  # no transformers, no internet, unknown model
        print(f"no tokenizer for {model}: {e!r}; token columns stay empty")
        return None

    def encode(req):
        if not isinstance(req, dict) or "messages" not in req:
            # shortcut: chat/completions only. Codex (Responses API) tried 2026-12-18: flattening its
            # namespace tools gets within 337-448 of vLLM's 8,426 tokens, not exact; needs vLLM's own
            # responses->chat conversion. Its cached_tokens (from the engine) are exact anyway
            return None
        ids = tok.apply_chat_template(chat_messages(req), tools=req.get("tools"), add_generation_prompt=True,
                                      tokenize=True)
        return np.asarray(ids if isinstance(ids, list) else ids["input_ids"])
    return encode


def common_prefix(a, b):
    """Length of the common prefix of two token arrays."""
    n = min(len(a), len(b))
    diff = np.flatnonzero(a[:n] != b[:n])
    return int(diff[0]) if diff.size else n


def request_rows(run_id, engine_run, records, encode):
    rows, seen_calls, prev, last_end = [], set(), None, None
    for i, rec in enumerate(sorted(records, key=lambda r: r["t_start"])):
        evs = events(rec)
        usage, finish, calls = summary(evs)
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        output = usage.get("completion_tokens", usage.get("output_tokens"))
        times = [t for t, ev in evs if t is not None and has_token(ev)]
        t0, req = rec["t_start"], rec.get("request")
        ids = encode(req) if encode else None
        kept = common_prefix(ids, prev) if ids is not None and prev is not None else None
        rows.append({
            "run_id": run_id, "engine_run": engine_run, "request_id": f"{run_id}/{i}", "seq": i,
            "path": rec.get("path"), "http_status": rec.get("status"),
            "success": rec.get("status") == 200 and "error" not in rec, "error": rec.get("error"),
            "stream": isinstance(req, dict) and req.get("stream") is True,
            "t_send_unix": t0, "t_end_unix": rec.get("t_end"),
            # tools, the agent's own work (and a human in chat) since the previous answer; < 0: in parallel
            "gap_before_s": t0 - last_end if last_end is not None else None,
            "t_first_token_unix": t0 + times[0] if times else None,
            "t_last_token_unix": t0 + times[-1] if times else None,
            "ttft_s": times[0] if times else None,
            "e2e_s": rec["t_end"] - t0 if rec.get("t_end") else None,
            "tpot_mean_s": (times[-1] - times[0]) / (output - 1) if times and output and output > 1 else None,
            "itl_s": [b - a for a, b in zip(times, times[1:])],
            "prompt_tokens": usage.get("prompt_tokens", usage.get("input_tokens")), "output_tokens": output,
            "cached_tokens": details.get("cached_tokens"),
            "template_tokens": len(ids) if ids is not None else None,
            "kept_prev_tokens": kept, "history_rewrite": kept < len(prev) if kept is not None else None,
            "finish_reason": finish, "tool_calls": len(calls), "tool_call_list": calls,
            "repeated_tool_calls": sum(c in seen_calls for c in calls),
            "messages": len(req.get("messages") or req.get("input") or []) if isinstance(req, dict) else None,
            "injected": ",".join(rec.get("injected", [])) or None,
            "_ids": ids,
        })
        seen_calls.update(calls)
        prev = ids if ids is not None else prev
        last_end = max(last_end or 0, rec.get("t_end") or t0)
    return rows


def add_shared_prefix(req):
    """shared_prefix_tokens: longest prefix shared with any earlier prompt to the same engine."""
    shared = pd.Series(None, index=req.index, dtype=object)
    for _, group in req.sort_values("t_send_unix").groupby("engine_run", sort=False):
        earlier = []
        for idx, ids in group["_ids"].items():
            if ids is not None:
                shared[idx] = max((common_prefix(ids, e) for e in earlier), default=0)
                earlier.append(ids)
    return req.assign(shared_prefix_tokens=shared).drop(columns="_ids")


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
    total = lambda col: pd.to_numeric(req[col]).sum(min_count=1)  # null, not 0, when never reported
    prompt, cached = total("prompt_tokens"), total("cached_tokens")
    wall = req["t_end_unix"].max() - req["t_send_unix"].min()
    model = busy_seconds(zip(req["t_send_unix"], req["t_end_unix"]))
    row.update({
        "requests": len(req), "failed_requests": int((~req["success"]).sum()),
        "prompt_tokens": prompt, "output_tokens": total("output_tokens"), "cached_tokens": cached,
        "cache_hit": cached / prompt if prompt else None,
        "shared_prefix": total("shared_prefix_tokens") / prompt if prompt else None,
        "history_rewrites": total("history_rewrite"),
        "token_check_failed": int((req["template_tokens"].notna() & req["prompt_tokens"].notna()
                                   & (req["template_tokens"] != req["prompt_tokens"])).sum()),
        "context_max": req["prompt_tokens"].max(), "tool_calls": int(req["tool_calls"].sum()),
        "repeated_tool_calls": int(req["repeated_tool_calls"].sum()),
        "finish_length": int((req["finish_reason"] == "length").sum()),
        "wall_s": wall, "model_s": model, "outside_model_s": wall - model,
        "ttft_p50_s": q("ttft_s", 0.5), "ttft_p95_s": q("ttft_s", 0.95),
        "itl_p50_s": itl.quantile(0.5) if len(itl) else None,
        "itl_p99_s": itl.quantile(0.99) if len(itl) else None,
    })
    return row


PERF_SUMMARY = ("energy_j", "power_w_mean_per_gpu", "util_gpu_pct_mean", "sm_clock_mhz_mean", "clock_droop",
                "throttled_sample_fraction", "joules_per_mtok", "tokens_per_s_per_tbps", "littles_law_residual",
                "server_request_queue_time_seconds_mean", "server_request_prefill_time_seconds_mean",
                "server_request_decode_time_seconds_mean")
GAUGES = {"vllm:kv_cache_usage_perc": "kv_usage", "vllm:num_requests_running": "running",
          "vllm:num_requests_waiting": "waiting"}
COUNTERS = {"vllm:num_preemptions_total": "preemptions", "vllm:prefix_cache_hits_total": "prefix_hits",
            "vllm:prefix_cache_queries_total": "prefix_queries", "vllm:estimated_flops_per_gpu_total": "flops",
            "vllm:estimated_read_bytes_per_gpu_total": "read_bytes",
            "process_cpu_seconds_total": "api_cpu_s"}  # vLLM's API server process (not EngineCore)
KV_BLOCK = ("kv_block_lifetime_seconds", "kv_block_idle_before_evict_seconds", "kv_block_reuse_gap_seconds")


def perf_tables(run_dir, manifest):
    """perf_stack's run of an engine run: {summary, server (one row per scrape), energy}, or None."""
    p = run_dir / manifest["perf_run"] if manifest.get("perf_run") else None
    if p is None or not (p / "summary.json").exists():
        return None
    raw = pd.read_parquet(p / "server_samples.parquet", columns=["t_unix", "metric", "value"])
    s = raw[raw["metric"].isin(list(GAUGES) + list(COUNTERS))].astype({"t_unix": float})  # merge_asof key
    total = lambda m: raw[raw["metric"] == m].groupby("t_unix")["value"].sum()
    kv_blocks = {}  # KV_METRICS=1: mean of each histogram over the run (perf does not diff these)
    for h in KV_BLOCK:
        sums, counts = total(f"vllm:{h}_sum"), total(f"vllm:{h}_count")
        n = counts.max() - counts.min() if len(counts) else 0
        kv_blocks[h] = (sums.max() - sums.min()) / n if n else None
    dev = pd.read_parquet(p / "devices.parquet") if (p / "devices.parquet").exists() else pd.DataFrame()
    if "owned_by_server" in dev and dev["owned_by_server"].any():
        dev = dev[dev["owned_by_server"]]
    server = (s.pivot_table(index="t_unix", columns="metric", values="value", aggfunc="sum")
              .rename(columns=GAUGES | COUNTERS).reset_index().sort_values("t_unix"))
    gpu = pd.read_parquet(p / "gpu_samples.parquet", columns=["t_unix", "gpu_index", "energy_mj", "mem_used_bytes"])
    used = gpu.groupby("gpu_index")["mem_used_bytes"].max() > 2**30  # the engine's GPUs; idle ones of an
    gpu = gpu[gpu["gpu_index"].isin(used[used].index)]                # exclusive 4-GPU job hold < 1 GiB
    # shortcut: energy summed over the engine's GPUs by sample time; fine for one GPU, align per GPU for TP
    energy = gpu.groupby("t_unix")["energy_mj"].sum().reset_index().dropna()
    peak = lambda c: float(dev[c].iloc[0]) if c in dev and len(dev) and pd.notna(dev[c].iloc[0]) else None
    return {"summary": json.loads((p / "summary.json").read_text()).get("metrics", {}),
            "server": server, "energy": energy, "kv_blocks": kv_blocks,
            "peak_tflops": peak("peak_flops_bf16"), "peak_gbps": peak("peak_hbm_bw_gbps")}


def add_server_state(requests, perf):
    """Engine gauges at the moment each request was sent (the last scrape before it)."""
    parts = []
    for engine_run, group in requests.groupby("engine_run", sort=False):
        server = perf.get(engine_run, {}).get("server") if perf.get(engine_run) else None
        cols = [c for c in ("kv_usage", "running", "waiting") if server is not None and c in server]
        if not cols:
            parts.append(group)
            continue
        state = server[["t_unix", *cols]].rename(columns={c: f"{c}_at_send" for c in cols})
        merged = pd.merge_asof(group.sort_values("t_send_unix"), state, left_on="t_send_unix",
                               right_on="t_unix", direction="backward").drop(columns="t_unix")
        parts.append(merged.set_axis(group.sort_values("t_send_unix").index))
    return pd.concat(parts).sort_index()


def perf_columns(row, req, perf):
    """GPU energy over the run's requests; for an engine run also perf's summary and engine maxima."""
    engine = perf.get(req["engine_run"].iloc[0]) if not req.empty else None
    if engine is not None and len(engine["energy"]) > 1:
        e = engine["energy"]
        at = lambda t: np.interp(t, e["t_unix"], e["energy_mj"]) / 1000
        row["gpu_energy_j"] = at(req["t_end_unix"].max()) - at(req["t_send_unix"].min())
    own = perf.get(row.get("run_id"))
    if own is None:
        return row
    row.update({f"perf_{k}": own["summary"].get(k) for k in PERF_SUMMARY})  # perf's: all GPUs of the job
    e = own["energy"]["energy_mj"]
    row["gpu_energy_j"] = (e.iloc[-1] - e.iloc[0]) / 1000 if len(e) > 1 else None  # the engine's GPUs only
    srv = own["server"]
    delta = lambda c: srv[c].max() - srv[c].min() if c in srv else None
    hits, queries = delta("prefix_hits"), delta("prefix_queries")
    row.update({f"{c}_max": srv[c].max() if c in srv else None for c in ("kv_usage", "running", "waiting")})
    flops, read, secs = delta("flops"), delta("read_bytes"), own["summary"].get("duration_s")
    row.update({"preemptions": delta("preemptions"), "engine_prefix_hit": hits / queries if queries else None,
                "engine_flops": flops, "engine_read_bytes": read, "engine_api_cpu_s": delta("api_cpu_s"),
                # vLLM's own FLOP/byte estimates (--enable-mfu-metrics) over perf's window, per GPU
                "mfu": flops / (secs * own["peak_tflops"] * 1e12) if flops and secs and own["peak_tflops"] else None,
                "mbu": read / (secs * own["peak_gbps"] * 1e9) if read and secs and own["peak_gbps"] else None})
    row.update({f"{h.removesuffix('_seconds')}_mean_s": v for h, v in own["kv_blocks"].items()})
    return row


def tool_rows(run_id, agent, path):
    """One row per tool call from the agent's own event log (agent.jsonl), for Pi, OpenCode and Codex."""
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        row = None
        if ev.get("type") == "tool_execution_end":  # Pi: only the duration, no start time
            ms = ev.get("durationMs")
            row = {"call_id": ev.get("toolCallId"), "tool": ev.get("toolName"), "t_start_unix": None,
                   "duration_s": ms / 1000 if ms is not None else None, "error": bool(ev.get("isError"))}
        elif ev.get("type") == "tool_use":  # OpenCode: start and end in ms
            part, state = ev.get("part") or {}, (ev.get("part") or {}).get("state") or {}
            t = state.get("time") or {}
            row = {"call_id": part.get("callID"), "tool": part.get("tool"),
                   "t_start_unix": t["start"] / 1000 if t.get("start") else None,
                   "duration_s": (t["end"] - t["start"]) / 1000 if t.get("start") and t.get("end") else None,
                   "error": state.get("status") == "error"}
        elif ev.get("type") == "item.completed":  # Codex
            # shortcut: Codex's events carry no times, so no duration; timestamp stdout lines if needed
            item = ev.get("item") or {}
            if item.get("type") == "command_execution":
                row = {"call_id": item.get("id"), "tool": "shell", "t_start_unix": None, "duration_s": None,
                       "error": item.get("exit_code") not in (0, None), "exit_code": item.get("exit_code")}
            elif item.get("type") == "tool_call":  # e.g. a tool Codex does not offer (job 1922827: apply_patch)
                row = {"call_id": item.get("id"), "tool": item.get("tool"), "t_start_unix": None,
                       "duration_s": None, "error": True}
        if row:
            rows.append({"run_id": run_id, "agent": agent, "exit_code": None} | row)
    return rows


def add_solved(runs):
    """Per engine run: solved (passed agent runs on it), energy_per_solved_j, output_tokens_per_solved."""
    if "perf_energy_j" not in runs or "passed" not in runs:
        return runs
    engine = runs["run_id"]
    if "serve_run" in runs:  # agent runs of a batch or serve job name their engine run
        engine = runs["serve_run"].where(runs["serve_run"].fillna("") != "", runs["run_id"])
    solved = runs["run_id"].map((runs["passed"] == True).groupby(engine).sum()).replace(0, np.nan)  # noqa: E712
    runs["solved"] = solved.where(runs["perf_energy_j"].notna())
    runs["energy_per_solved_j"] = runs["gpu_energy_j"] / runs["solved"]
    if "output_tokens" in runs:
        tokens = runs["run_id"].map(runs.groupby(engine)["output_tokens"].sum(min_count=1))
        runs["output_tokens_per_solved"] = tokens / runs["solved"]
    return runs


def analyze(root, tokenizer=hf_tokenizer):
    """-> requests, runs, tools tables. tokenizer(model, revision) -> encode(request) -> token ids, or None."""
    req_frames, manifests, encoders, perf, cpu, scores, tools = [], [], {}, {}, {}, {}, []
    for run in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        mpath, lpath = run / "manifest.json", run / "llm.jsonl"
        if not mpath.exists() and not lpath.exists():
            continue
        manifest = json.loads(mpath.read_text()) if mpath.exists() else {"run_id": run.name}
        records = [json.loads(line) for line in lpath.read_text().splitlines()] if lpath.exists() else []
        key = (manifest.get("model"), manifest.get("model_revision"))
        if records and key[0] and key not in encoders:
            encoders[key] = tokenizer(*key)
        run_id = manifest.get("run_id", run.name)
        req_frames.append(pd.DataFrame(request_rows(run_id, manifest.get("serve_run") or run_id, records,
                                                    encoders.get(key))))
        manifests.append(manifest)
        perf[run_id] = perf_tables(run, manifest)
        tools += tool_rows(run_id, manifest.get("agent"), run / "agent.jsonl")
        if (run / "cpu-agent.json").exists():  # CPU_STATS=1
            cpu[run_id] = json.loads((run / "cpu-agent.json").read_text())
        if (run / "score.json").exists():  # the task's own metrics from its check (tasks/*/check.py)
            score = json.loads((run / "score.json").read_text())
            scores[run_id] = {f"score_{k}": v for k, v in score.items() if not isinstance(v, (list, dict))}
    requests = pd.concat(req_frames, ignore_index=True) if any(len(f) for f in req_frames) else pd.DataFrame()
    if not requests.empty:
        requests = add_server_state(add_shared_prefix(requests), perf)
    tools = pd.DataFrame(tools)
    runs = []
    for m in manifests:
        req = requests[requests["run_id"] == m.get("run_id")] if not requests.empty else requests
        row = perf_columns(run_row(m, req), req, perf)
        c = cpu.get(m.get("run_id"))
        if c:
            row.update({f"agent_{k}": c[k] for k in ("user_s", "sys_s", "max_rss_kb", "nivcsw", "nvcsw")})
            row["agent_cpu_util"] = (c["user_s"] + c["sys_s"]) / c["wall_s"] if c["wall_s"] else None
        row.update(scores.get(m.get("run_id"), {}))
        t = tools[tools["run_id"] == m.get("run_id")] if not tools.empty else tools
        if not t.empty:
            row.update({"tool_calls_logged": len(t), "tool_errors": int(t["error"].sum()),
                        "tool_s": t["duration_s"].sum(min_count=1)})
        runs.append(row)
    return requests, add_solved(pd.DataFrame(runs)), tools


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", help="folder that holds run folders, e.g. results/")
    parser.add_argument("--out", help="where to write the tables (default: root)")
    args = parser.parse_args()
    requests, runs, tools = analyze(args.root)
    out = Path(args.out or args.root)
    requests.to_parquet(out / "requests.parquet", index=False)
    runs.to_parquet(out / "runs.parquet", index=False)
    tools.to_parquet(out / "tools.parquet", index=False)
    print(f"{len(runs)} runs, {len(requests)} requests, {len(tools)} tool calls -> {out}/"
          "runs.parquet, requests.parquet, tools.parquet")
    cols = [c for c in ("run_id", "mode", "status", "passed", "requests", "prompt_tokens", "cache_hit",
                        "shared_prefix", "history_rewrites", "repeated_tool_calls", "token_check_failed",
                        "context_max", "model_s", "outside_model_s") if c in runs]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(runs[cols].to_string(index=False))


if __name__ == "__main__":
    main()
