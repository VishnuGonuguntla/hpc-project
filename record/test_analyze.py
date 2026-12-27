import json

import numpy as np
import pytest

from record.analyze import analyze, chat_messages, common_prefix, events, tool_rows


def char_tokens(model, revision):
    """Stand-in for the Hugging Face tokenizer: one token per byte of the messages, no closing bracket."""
    return lambda req: np.frombuffer(json.dumps(chat_messages(req))[:-1].encode(), dtype=np.uint8)


def sse(*events):
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def chunk(delta=None, finish=None, usage=None):
    e = {"choices": [{"delta": delta or {}, "finish_reason": finish}] if usage is None else []}
    return e | ({"usage": usage} if usage else {})


def record(t0, messages, response, chunk_times):
    """One llm.jsonl line; each SSE event arrives in its own chunk at the given time."""
    ends, pos = [], 0
    for block in response.encode().split(b"\n\n")[:-1]:
        pos += len(block) + 2
        ends.append(pos)
    return {"t_start": t0, "t_end": t0 + chunk_times[-1] + 0.01, "status": 200, "path": "/v1/chat/completions",
            "request": {"stream": True, "messages": messages, "tools": [{"name": "bash"}]},
            "chunks": [[t, e] for t, e in zip(chunk_times, ends)], "response": response}


def test_requests_and_run_tables(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    first = [{"role": "user", "content": "fix hello.txt"}]
    r1 = sse(chunk({"role": "assistant", "content": ""}), chunk({"reasoning": "think"}),
             chunk({"tool_calls": [{"id": "c1", "index": 0, "function": {"name": "bash", "arguments": '{"cmd": '}}]}),
             chunk(finish="tool_calls"),
             chunk(usage={"prompt_tokens": 100, "completion_tokens": 3,
                          "prompt_tokens_details": {"cached_tokens": 0}}))
    second = first + [{"role": "assistant", "content": "ok"}, {"role": "tool", "content": "done"}]
    r2 = sse(chunk({"content": "Done"}), chunk({"content": "."}), chunk(finish="stop"),
             chunk(usage={"prompt_tokens": 140, "completion_tokens": 2,
                          "prompt_tokens_details": {"cached_tokens": 96}}))
    lines = [record(1000.0, first, r1, [0.05, 0.2, 0.3, 0.31, 0.32, 0.33]),
             record(1002.0, second, r2, [0.1, 0.15, 0.16, 0.17, 0.18])]
    (run / "llm.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (run / "manifest.json").write_text(json.dumps({"run_id": "run1", "mode": "agent", "passed": True, "model": "m"}))

    requests, runs, _ = analyze(tmp_path, char_tokens)
    a, b = requests.to_dict("records")
    assert a["ttft_s"] == 0.2 and a["itl_s"] == pytest.approx([0.1]) and a["tool_calls"] == 1
    assert a["finish_reason"] == "tool_calls" and a["prompt_tokens"] == 100 and a["shared_prefix_tokens"] == 0
    assert list(a["tool_call_list"]) == ['bash {"cmd": '] and a["history_rewrite"] is None
    assert b["ttft_s"] == 0.1 and b["tpot_mean_s"] == pytest.approx(0.05) and b["cached_tokens"] == 96
    first = len(json.dumps(first)) - 1
    assert b["shared_prefix_tokens"] == b["kept_prev_tokens"] == first and b["history_rewrite"] is False
    (r,) = runs.to_dict("records")
    assert r["requests"] == 2 and r["cached_tokens"] == 96 and r["context_max"] == 140
    assert r["cache_hit"] == pytest.approx(96 / 240) and r["history_rewrites"] == 0
    assert r["model_s"] == pytest.approx(0.34 + 0.19) and r["outside_model_s"] == pytest.approx(2.19 - 0.53)


def test_non_streamed_response_and_missing_usage(tmp_path):
    run = tmp_path / "run2"
    run.mkdir()
    resp = {"choices": [{"message": {"content": "hi", "tool_calls": [{"id": "x"}]}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
    rec = {"t_start": 1.0, "t_end": 2.0, "status": 200, "request": {"messages": []}, "response": json.dumps(resp)}
    (run / "llm.jsonl").write_text(json.dumps(rec) + "\n")
    requests, runs, _ = analyze(tmp_path, lambda model, revision: None)
    (a,) = requests.to_dict("records")
    assert a["ttft_s"] is None and a["tool_calls"] == 1 and a["output_tokens"] == 1
    assert runs["cached_tokens"].isna().all()  # never reported: null, not 0


def test_events_time_comes_from_the_chunk_that_completes_the_event():
    text = sse({"a": 1}, {"b": 2})
    half = len(text.encode()) // 2  # the first chunk ends inside the second event
    evs = events({"response": text, "chunks": [[0.1, half], [0.5, len(text.encode())]]})
    assert evs == [(0.1, {"a": 1}), (0.5, {"b": 2})]


def test_common_prefix():
    a = lambda *x: np.array(x)
    assert common_prefix(a(1, 2, 3), a(1, 2, 9)) == 2 and common_prefix(a(), a(1)) == 0
    assert common_prefix(a(1, 2), a(1, 2, 3)) == 2


def lines(*recs):
    return "".join(json.dumps(r) + "\n" for r in recs)


def test_shared_prefix_across_agents_rewrites_and_loops(tmp_path):
    """Two agents on one engine share their start; agent B rewrites its history and repeats a call."""
    call = sse(chunk({"tool_calls": [{"id": "c", "index": 0, "function": {"name": "bash", "arguments": "make"}}]}))
    sys_msg = {"role": "developer", "content": [{"type": "text", "text": "You are an agent."}]}
    ask = {"role": "user", "content": "go"}
    mk = lambda t, msgs: {"t_start": t, "t_end": t + 1, "status": 200, "request": {"messages": msgs},
                          "response": call, "chunks": [[0.5, len(call)]]}
    for name, recs, serve in [("a", [mk(1, [sys_msg, ask])], "batch"),
                              ("b", [mk(2, [sys_msg, ask]), mk(4, [sys_msg, ask, {"role": "assistant", "content": "x"}]),
                                     mk(6, [sys_msg, {"role": "user", "content": "again"}])], "batch")]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "llm.jsonl").write_text(lines(*recs))
        (tmp_path / name / "manifest.json").write_text(json.dumps({"run_id": name, "serve_run": serve, "model": "m"}))
    requests, runs, _ = analyze(tmp_path, char_tokens)
    b = requests[requests["run_id"] == "b"].to_dict("records")
    assert b[0]["shared_prefix_tokens"] == b[0]["template_tokens"]  # the same start as agent A's prompt
    assert [r["history_rewrite"] for r in b] == [None, False, True]
    assert [r["repeated_tool_calls"] for r in b] == [0, 1, 1]
    assert chat_messages({"messages": [sys_msg]})[0] == {"role": "system", "content": "You are an agent."}
    rb = runs.set_index("run_id").loc["b"]
    assert rb["history_rewrites"] == 1 and rb["repeated_tool_calls"] == 2


def test_perf_tables_join(tmp_path):
    """An engine run with perf_stack tables: per-request engine state, energy per run, engine summary."""
    import pandas as pd
    eng, agent = tmp_path / "batch", tmp_path / "agent"
    p = eng / "perf/d/r"
    p.mkdir(parents=True)
    agent.mkdir()
    (p / "summary.json").write_text(json.dumps({"metrics": {"energy_j": 300.0, "littles_law_residual": 0.01,
                                                             "duration_s": 10.0}}))
    rows = [(t, m, v) for t, kv, run, hits in [(10, 0.0, 0, 0), (12, 0.2, 1, 50), (14, 0.5, 2, 90)]
            for m, v in [("vllm:kv_cache_usage_perc", kv), ("vllm:num_requests_running", run),
                         ("vllm:prefix_cache_hits_total", hits), ("vllm:prefix_cache_queries_total", 2 * hits),
                         ("vllm:estimated_flops_per_gpu_total", hits * 1e12),
                         ("vllm:kv_block_lifetime_seconds_sum", hits / 10), ("vllm:kv_block_lifetime_seconds_count", hits)]]
    pd.DataFrame(rows, columns=["t_unix", "metric", "value"]).to_parquet(p / "server_samples.parquet")
    pd.DataFrame({"t_unix": [10.0, 20.0, 10.0, 20.0], "gpu_index": [0, 0, 1, 1],  # GPU 1: idle, left out
                  "energy_mj": [0.0, 1_000_000.0, 0.0, 500_000.0],
                  "mem_used_bytes": [3e10, 3e10, 5e8, 5e8]}).to_parquet(p / "gpu_samples.parquet")
    pd.DataFrame({"peak_flops_bf16": [300.0], "peak_hbm_bw_gbps": [1500.0]}).to_parquet(p / "devices.parquet")
    (eng / "manifest.json").write_text(json.dumps({"run_id": "batch", "mode": "batch", "perf_run": "perf/d/r"}))
    (agent / "manifest.json").write_text(json.dumps({"run_id": "agent", "serve_run": "batch", "passed": True}))
    (agent / "cpu-agent.json").write_text(json.dumps({"user_s": 1.0, "sys_s": 0.5, "max_rss_kb": 2048,
                                                      "nivcsw": 7, "nvcsw": 9, "wall_s": 3.0}))
    (agent / "score.json").write_text(json.dumps({"task": "jacobi-omp", "of_ref": 0.8, "load_before": [1, 2]}))
    rec = lambda t: {"t_start": t, "t_end": t + 2, "status": 200, "method": "POST", "request": {}, "response": ""}
    (agent / "llm.jsonl").write_text(lines(rec(11.0), rec(13.0)))
    requests, runs, _ = analyze(tmp_path, lambda m, v: None)
    assert list(requests["kv_usage_at_send"]) == [0.0, 0.2] and list(requests["running_at_send"]) == [0, 1]
    assert requests["gap_before_s"].isna().iloc[0] and requests["gap_before_s"].iloc[1] == 0.0  # sent as the first one ended
    r = runs.set_index("run_id")
    assert r.loc["agent", "gpu_energy_j"] == pytest.approx(400.0)  # 11 s .. 15 s of 100 J/s
    assert r.loc["batch", "perf_energy_j"] == 300.0 and r.loc["batch", "kv_usage_max"] == 0.5
    assert r.loc["batch", "engine_prefix_hit"] == pytest.approx(0.5) and r.loc["batch", "running_max"] == 2
    # 90e12 FLOPs in 10 s on a 300 TFLOPS GPU; 90 blocks lived 9 s in all
    assert r.loc["batch", "mfu"] == pytest.approx(0.03) and r.loc["batch", "kv_block_lifetime_mean_s"] == pytest.approx(0.1)
    assert r.loc["batch", "solved"] == 1 and r.loc["batch", "energy_per_solved_j"] == 1000.0
    assert r.loc["agent", "agent_cpu_util"] == pytest.approx(0.5) and r.loc["agent", "agent_nivcsw"] == 7
    assert r.loc["agent", "score_of_ref"] == 0.8 and "score_load_before" not in r  # lists left out


def test_tool_rows_of_pi_opencode_and_codex(tmp_path):
    events = {
        "pi": [{"type": "tool_execution_start", "toolCallId": "a", "toolName": "bash"},
               {"type": "tool_execution_end", "toolCallId": "a", "toolName": "bash", "durationMs": 250, "isError": True}],
        "opencode": [{"type": "tool_use", "part": {"tool": "read", "callID": "b",
                      "state": {"status": "completed", "time": {"start": 1000, "end": 1500}}}}],
        "codex": [{"type": "item.completed", "item": {"id": "c", "type": "command_execution", "exit_code": 2}},
                  {"type": "item.completed", "item": {"id": "d", "type": "tool_call", "tool": "apply_patch"}},
                  {"type": "item.completed", "item": {"id": "e", "type": "agent_message", "text": "done"}}],
    }
    got = {}
    for agent, evs in events.items():
        (tmp_path / agent).write_text(lines(*evs))
        got[agent] = [(r["tool"], r["duration_s"], r["error"], r["exit_code"]) for r in tool_rows("x", agent, tmp_path / agent)]
    assert got == {"pi": [("bash", 0.25, True, None)], "opencode": [("read", 0.5, False, None)],
                   "codex": [("shell", None, True, 2), ("apply_patch", None, True, None)]}
