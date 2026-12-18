"""llm.jsonl files -> the request log that perf_stack's `perf observe --requests` reads, on stdout.

    python3 -m record.perf_requests results/*_<jobid>_*/llm.jsonl > perf-requests.jsonl

One line per model request (POST .../completions or .../responses; GET /v1/models etc. never reach
vLLM's request histograms, so they are left out). Keys are those of perf's schema.REQUESTS.
"""
import json
import sys

from record.analyze import request_rows

KEYS = ("t_send_unix", "t_first_token_unix", "t_last_token_unix", "ttft_s", "e2e_s", "tpot_mean_s",
        "itl_s", "prompt_tokens", "output_tokens", "success", "finish_reason", "http_status", "error")


def perf_rows(records):
    model_calls = [r for r in records if r.get("method") == "POST"
                   and r.get("path", "").endswith(("/completions", "/responses"))]
    for row in request_rows("", "", model_calls, None):
        row["t_last_token_unix"] = row["t_last_token_unix"] or row["t_end_unix"] or row["t_send_unix"]
        yield {k: row[k] for k in KEYS if row.get(k) is not None}


def main():
    for path in sys.argv[1:]:
        with open(path) as f:
            for rec in perf_rows([json.loads(line) for line in f if line.strip()]):
                print(json.dumps(rec))


if __name__ == "__main__":
    main()
