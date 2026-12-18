"""Measure someone else's traffic: a coding agent instead of our load generator.

``perf observe`` starts the same collectors as ``perf run`` (``/metrics`` scraper,
GPU sampler) and passes the same drain barriers, but sends no requests itself:

    1. collectors on, metric contract checked, server drained
    2. prints ``PERF_READY <run folder>``: the client may start now
    3. waits until its stdin is closed: the client is done
    4. server drained again, the client's request log is read, the run is written

The client logs one JSON line per model request to the ``--requests`` file. The
keys are a subset of ``schema.REQUESTS``; ``t_send_unix``, ``t_last_token_unix``
and ``success`` are required, everything else is optional (a non-streaming client
has no ``t_first_token_unix``, so no TTFT or ITL on the client side; the server's
histograms still have them). Unknown keys are an error, so a typo fails loudly
instead of becoming an empty column.

Because both drains bracket exactly the client's requests, the keystone check
still holds: the server's e2e histogram count must equal the client's successful
requests. That fails if anything else used the server during the run.
"""
from __future__ import annotations

import json
from pathlib import Path

from perf.ingest import schema

REQUIRED = ("t_send_unix", "t_last_token_unix", "success")
LOADGEN = "agent"


def read_requests(path: Path | str, loadgen: str = LOADGEN) -> list[dict]:
    """The client's request log -> rows for ``schema.REQUESTS`` (without run_id)."""
    path = Path(path)
    if not path.exists():               # the client never got to send a request
        return []
    known = set(schema.REQUESTS.names) - {"run_id"}
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        unknown = set(rec) - known
        if unknown:
            raise ValueError(f"{path}:{n}: unknown key(s) {sorted(unknown)}; "
                             f"allowed: {sorted(known)}")
        missing = [k for k in REQUIRED if rec.get(k) is None]
        if missing:
            raise ValueError(f"{path}:{n}: missing {missing}")
        row = {"request_id": f"r{n}", "phase": "measure", "loadgen": loadgen,
               "client_worker": 0, "itl_s": [], **rec}
        if row.get("e2e_s") is None:
            row["e2e_s"] = row["t_last_token_unix"] - row["t_send_unix"]
        if row.get("ttft_s") is None and row.get("t_first_token_unix") is not None:
            row["ttft_s"] = row["t_first_token_unix"] - row["t_send_unix"]
        rows.append(row)
    return rows
