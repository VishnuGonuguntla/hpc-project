import json

import pytest

from record.analyze import analyze, common_prefix, events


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
             chunk({"tool_calls": [{"id": "c1", "index": 0, "function": {"name": "bash"}}]}),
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
    (run / "manifest.json").write_text(json.dumps({"run_id": "run1", "mode": "agent", "passed": True}))

    requests, runs = analyze(tmp_path)
    a, b = requests.to_dict("records")
    assert a["ttft_s"] == 0.2 and a["itl_s"] == pytest.approx([0.1]) and a["tool_calls"] == 1
    assert a["finish_reason"] == "tool_calls" and a["prompt_tokens"] == 100 and a["reuse_possible_tokens"] == 0
    assert b["ttft_s"] == 0.1 and b["tpot_mean_s"] == pytest.approx(0.05) and b["cached_tokens"] == 96
    assert 0 < b["reuse_possible_tokens"] < 140  # shares tools and the first message with request 0
    (r,) = runs.to_dict("records")
    assert r["requests"] == 2 and r["cached_tokens"] == 96 and r["context_max"] == 140
    assert r["cache_hit"] == pytest.approx(96 / 240)
    assert r["model_s"] == pytest.approx(0.34 + 0.19) and r["outside_model_s"] == pytest.approx(2.19 - 0.53)


def test_non_streamed_response_and_missing_usage(tmp_path):
    run = tmp_path / "run2"
    run.mkdir()
    resp = {"choices": [{"message": {"content": "hi", "tool_calls": [{"id": "x"}]}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
    rec = {"t_start": 1.0, "t_end": 2.0, "status": 200, "request": {"messages": []}, "response": json.dumps(resp)}
    (run / "llm.jsonl").write_text(json.dumps(rec) + "\n")
    requests, runs = analyze(tmp_path)
    (a,) = requests.to_dict("records")
    assert a["ttft_s"] is None and a["tool_calls"] == 1 and a["output_tokens"] == 1
    assert runs["cached_tokens"].isna().all()  # never reported: null, not 0


def test_events_time_comes_from_the_chunk_that_completes_the_event():
    text = sse({"a": 1}, {"b": 2})
    half = len(text.encode()) // 2  # the first chunk ends inside the second event
    evs = events({"response": text, "chunks": [[0.1, half], [0.5, len(text.encode())]]})
    assert evs == [(0.1, {"a": 1}), (0.5, {"b": 2})]


def test_common_prefix():
    assert common_prefix("abcdef", "abcxyz") == 3 and common_prefix("", "a") == 0 and common_prefix("ab", "ab") == 2
