"""Invariant checks. A failure here means the numbers must not be reported.

These are assertions, not warnings, because every one of them has a silent
failure mode that produces plausible-looking output.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from perf.collectors import registry as R

#: Absolute per-request client-side overhead we tolerate between the server's
#: own mean latency and the client's. HTTP + SSE parsing + event-loop wakeups.
OVERHEAD_BUDGET_S = 0.030


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""

    def line(self) -> str:
        return f"[{'PASS' if self.ok else 'FAIL'}] {self.name}" + (f" -- {self.detail}" if self.detail else "")


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append(Check(name, ok, detail))

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def describe(self) -> str:
        return "\n".join(c.line() for c in self.checks)


def validate(run) -> Report:
    r = Report()
    m = run.manifest
    req = run.requests
    measured = req[req.phase == "measure"] if "phase" in req else req
    ok_reqs = measured[measured.success] if "success" in measured else measured

    r.add("manifest status is not invalid",
          not m.get("invalid_reasons"),
          ", ".join(m.get("invalid_reasons", [])))

    # the keystone: ties client clock, server clock, parser and diffing together
    hw = run.hist_windows
    e2e = hw[hw.metric == R.E2E] if not hw.empty else hw
    if not len(e2e):
        r.add("e2e histogram diff present", False, "no diffed e2e histogram")
    else:
        n_hist = float(e2e.n.iloc[0])
        r.add("histogram count delta == client successful request count",
              abs(n_hist - len(ok_reqs)) < 0.5,
              f"histogram dn={n_hist:.0f}, client={len(ok_reqs)}")
        mean_hist = float(e2e.mean_s.iloc[0]) if e2e.mean_s.notna().iloc[0] else None
        if mean_hist and len(ok_reqs):
            mean_client = float(ok_reqs.e2e_s.mean())
            gap = mean_client - mean_hist
            rel = abs(gap) / mean_client
            # The client always measures a little more than the server: it pays
            # HTTP, SSE parsing and event-loop scheduling on top. That overhead is
            # roughly constant per request, so on short requests it is a large
            # *fraction* of a small number. Budget it in absolute terms, and
            # require the sign: the server cannot legitimately report MORE than
            # the client observed.
            budget_s = max(0.05 * mean_client, OVERHEAD_BUDGET_S)
            r.add("client/server mean e2e agree within the client-overhead budget",
                  -1e-3 <= gap <= budget_s,
                  f"server={mean_hist:.4f}s client={mean_client:.4f}s "
                  f"gap={gap*1000:.1f}ms ({rel*100:.2f}%), budget={budget_s*1000:.1f}ms "
                  f"-- the gap is client-side overhead")

    # monotone counters across every consecutive scrape
    srv = run.server
    if not srv.empty:
        bad = []
        for name in (R.PROMPT_TOKENS, R.GENERATION_TOKENS, R.PREFIX_CACHE_QUERIES):
            s = srv[srv.metric == name].sort_values("scrape_seq")
            if s.empty:
                continue
            vals = s.groupby("scrape_seq", observed=True).value.sum().to_numpy()
            if np.any(np.diff(vals) < -1e-9):
                bad.append(name)
        r.add("cumulative counters never decrease", not bad,
              f"counter reset on {bad}" if bad else "")

    # sampling health: a sampler that fell behind is a silently wrong run
    coll = m.get("collectors", {}) or {}
    scrape = coll.get("scrape") or {}
    if scrape.get("gap_p99_s") and coll.get("metrics_interval_s"):
        ratio = scrape["gap_p99_s"] / coll["metrics_interval_s"]
        r.add("scrape interval p99 < 2x requested", ratio < 2.0, f"ratio={ratio:.2f}")
    gpu_s = (m.get("gpu") or {}).get("sampling") or {}
    if gpu_s.get("p99_s") and gpu_s.get("requested_s"):
        ratio = gpu_s["p99_s"] / gpu_s["requested_s"]
        r.add("gpu sample interval p99 < 2x requested", ratio < 2.0,
              f"ratio={ratio:.2f}, skipped={gpu_s.get('skipped')}")

    # Little's law: fails if clock alignment or window boundaries are wrong
    d = run.derived().values
    resid = d.get("littles_law_residual")
    if resid is not None:
        r.add("Little's law residual < 10%", resid < 0.10,
              f"residual={resid*100:.2f}% "
              f"(server in-flight gauge={d.get('concurrency_server_inflight', float('nan')):.2f} "
              f"vs rate x server mean e2e={d.get('concurrency_predicted_server', float('nan')):.2f}; "
              f"client variant={(d.get('littles_law_residual_client') or float('nan'))*100:.1f}%, "
              f"higher by the client's own overhead)")

    # fleet guards
    dev = run.devices
    if not dev.empty:
        srv_spec = (m.get("resolved_spec", {}).get("server", {}) or {})
        eff = srv_spec.get("quantization") or srv_spec.get("dtype")
        if eff == "fp8":
            bad = dev[(dev.owned_by_server) & (~dev.supports_fp8.fillna(False))]
            r.add("fp8 requested only on GPUs that support it", bad.empty,
                  f"{list(bad.gpu_name.unique())} have no FP8 tensor cores" if len(bad) else "")
        if "mig_mode" in dev and dev.mig_mode.fillna(False).any():
            r.add("profiling ratios suppressed under MIG",
                  "profiling_ratios" in run.derived().unavailable,
                  "MIG is on; SM_ACTIVE has a known >100% defect per instance")
        if "exclusive" in dev and not dev.exclusive.fillna(True).all():
            r.add("energy/cost suppressed on shared GPUs",
                  "energy" in run.derived().unavailable or "cost" in run.derived().unavailable,
                  "a shared GPU's energy includes another process's work")
        if "power_limit_w" in dev and dev[dev.owned_by_server].power_limit_w.isna().any():
            r.add("configurable TDP recorded", False,
                  "power_limit_w is null: energy-per-token is not comparable across runs")

    return r
