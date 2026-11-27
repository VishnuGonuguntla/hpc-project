"""Wrapper around ``vllm bench serve``.

Reused rather than reimplemented: it is the load generator people publish
numbers from, so using it makes our figures comparable. Two things it cannot do,
which is why :mod:`perf.load.async_client` also exists:

* ``--save-detailed`` emits **index-aligned arrays with no request IDs**, so its
  rows cannot be joined to anything server-side.
* It runs in the *server's* Python environment, because it ships with vLLM. That
  makes it a subprocess across an env boundary with JSON as the only contract.

A warning worth heeding: if this runs on the GPU node, its own async client
competes for CPU with vLLM's scheduler and inflates the TTFT it reports. Run it
on a client node, or pin it to separate cores and record that in the manifest.

Percentiles are recomputed from the per-request arrays rather than read from
bench's summary, so the definitions stay ours and stable across vLLM versions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from perf.transport import Completed, LocalTransport, Transport

#: Keys bench has used for the per-request arrays, across versions.
_TTFT_KEYS = ("ttfts", "ttft", "ttfts_s")
_TPOT_KEYS = ("tpots", "tpot", "tpots_s")
_ITL_KEYS = ("itls", "itl", "itls_s")
_E2E_KEYS = ("e2els", "e2el", "latencies")
_IN_KEYS = ("input_lens", "prompt_lens", "input_tokens")
_OUT_KEYS = ("output_lens", "generated_lens", "output_tokens")


def _first(data: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in data:
            return data[k]
    return None


@dataclass
class BenchServeResult:
    raw: dict
    records: list[dict]

    @property
    def n(self) -> int:
        return len(self.records)


class BenchServeRunner:
    def __init__(self, base_url: str, model: str, transport: Transport | None = None,
                 vllm_bin: str = "vllm", taskset_cpus: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.transport = transport or LocalTransport()
        self.vllm_bin = vllm_bin
        # record this in the manifest: it changes what TTFT you measure
        self.taskset_cpus = taskset_cpus

    def argv(self, *, result_dir: str, result_filename: str, num_prompts: int,
             input_len: int, output_len: int, request_rate: float | None = None,
             concurrency: int | None = None, seed: int = 1234,
             metadata: dict | None = None, extra: list[str] | None = None) -> list[str]:
        cmd = [self.vllm_bin, "bench", "serve",
               "--backend", "openai",
               "--base-url", self.base_url,
               "--model", self.model,
               "--dataset-name", "random",
               "--random-input-len", str(input_len),
               "--random-output-len", str(output_len),
               "--num-prompts", str(num_prompts),
               "--seed", str(seed),
               "--percentile-metrics", "ttft,tpot,itl,e2el",
               "--metric-percentiles", "50,90,95,99",
               "--save-result", "--save-detailed",
               "--result-dir", result_dir,
               "--result-filename", result_filename]
        if request_rate is not None:
            cmd += ["--request-rate", str(request_rate)]
        if concurrency is not None:
            cmd += ["--max-concurrency", str(concurrency)]
        for key, value in (metadata or {}).items():
            cmd += ["--metadata", f"{key}={value}"]
        cmd += extra or []
        if self.taskset_cpus:
            cmd = ["taskset", "-c", self.taskset_cpus, *cmd]
        return cmd

    def run(self, *, out_json: Path, timeout: float = 3600.0, **kwargs) -> tuple[Completed, Path]:
        out_json = Path(out_json)
        argv = self.argv(result_dir=str(out_json.parent),
                         result_filename=out_json.name, **kwargs)
        res = self.transport.run(argv, timeout=timeout)
        if self.transport.name != "local":
            self.transport.pull(str(out_json), out_json)
        return res, out_json


def parse_result(path: Path | str, run_id: str, phase: str = "measure") -> BenchServeResult:
    """Turn bench's JSON into ``requests.parquet`` rows.

    The arrays are positional only, so ``request_id`` is synthesized as
    ``bench-<i>``. It is NOT joinable to server-side data -- that is the whole
    reason the built-in client exists.
    """
    data = json.loads(Path(path).read_text())
    ttfts = _first(data, _TTFT_KEYS) or []
    tpots = _first(data, _TPOT_KEYS) or []
    itls = _first(data, _ITL_KEYS) or []
    e2es = _first(data, _E2E_KEYS) or []
    in_lens = _first(data, _IN_KEYS) or []
    out_lens = _first(data, _OUT_KEYS) or []

    n = max(len(ttfts), len(e2es), len(out_lens))
    rows: list[dict] = []
    for i in range(n):
        ttft = float(ttfts[i]) if i < len(ttfts) else None
        e2e = float(e2es[i]) if i < len(e2es) else None
        out_tok = int(out_lens[i]) if i < len(out_lens) else 0
        per_req_itl = itls[i] if i < len(itls) and isinstance(itls[i], (list, tuple)) else []
        # our definition, not bench's: stable across vLLM versions
        tpot = None
        if e2e is not None and ttft is not None and out_tok > 1:
            tpot = (e2e - ttft) / (out_tok - 1)
        elif i < len(tpots):
            tpot = float(tpots[i]) or None
        rows.append({
            "run_id": run_id, "request_id": f"bench-{i}", "phase": phase,
            "loadgen": "vllm-bench", "client_worker": None,
            "t_send_unix": None, "t_first_token_unix": None, "t_last_token_unix": None,
            "ttft_s": ttft, "e2e_s": e2e, "tpot_mean_s": tpot,
            "itl_s": [float(x) for x in per_req_itl],
            "prompt_tokens": int(in_lens[i]) if i < len(in_lens) else None,
            "output_tokens": out_tok,
            "success": bool(e2e is not None and out_tok > 0),
            "finish_reason": None, "http_status": 200 if e2e is not None else 0,
            "error": None,
        })
    return BenchServeResult(raw=data, records=rows)
