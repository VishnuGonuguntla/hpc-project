"""``perf`` -- the command line for the performance stack."""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def cmd_doctor(args) -> int:
    """Report what this machine can actually collect, without raising."""
    import platform
    rows = [("python", platform.python_version()), ("platform", platform.platform())]

    for mod in ("pyarrow", "pandas", "numpy", "httpx", "starlette", "uvicorn"):
        try:
            rows.append((mod, __import__(mod).__version__))
        except Exception:                                   # noqa: BLE001
            rows.append((mod, "ABSENT"))

    try:
        import pynvml  # noqa: F401
        rows.append(("nvml", "present"))
    except Exception:                                       # noqa: BLE001
        rows.append(("nvml", "absent"))
    rows.append(("dcgmi", shutil.which("dcgmi") or "absent"))
    rows.append(("nvidia-smi", shutil.which("nvidia-smi") or "absent"))
    rows.append(("docker", shutil.which("docker") or "absent"))
    rows.append(("vllm", shutil.which("vllm") or "absent (expected: it lives in the server env)"))

    from perf.collectors.gpu_agent import pick_backend
    backend = pick_backend("auto")
    rows.append(("gpu_backend", backend.name))
    devs = backend.devices()
    rows.append(("gpu_count", str(len(devs))))
    backend.close()

    from perf.gpus import lookup, missing_peaks, table
    rows.append(("gpu_sku_table", f"{len(table())} SKUs"))
    for d in devs:
        sku = lookup(d.get("gpu_name", ""))
        miss = missing_peaks(sku)
        rows.append((f"  gpu{d['gpu_index']}",
                     f"{d.get('gpu_name')} -> {sku.key if sku else 'UNKNOWN SKU'}"
                     + (f"; missing {miss}" if miss else "")))

    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"{k:<{width}}  {v}")
    return 0


def cmd_mock(args) -> int:
    import uvicorn
    from perf.mock.fake_vllm import EngineConfig, make_app
    cfg = EngineConfig(max_num_seqs=args.max_num_seqs, kv_blocks=args.kv_blocks,
                       step_s=args.step_s, prefix_hit_rate=args.prefix_hit_rate)
    print(f"mock vLLM on http://127.0.0.1:{args.port} "
          f"(max_num_seqs={cfg.max_num_seqs}, kv_blocks={cfg.kv_blocks})", file=sys.stderr)
    uvicorn.run(make_app(cfg), host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def _spec_from_args(args):
    from perf.config import load
    overrides: dict = {}
    for item in args.set or []:
        key, _, raw = item.partition("=")
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
        overrides[key] = value
    if args.base_url:
        overrides["server.base_url"] = args.base_url
    if args.no_collect:
        overrides["collect.enabled"] = False
    return load(args.config, model=args.model, workload=args.workload, overrides=overrides)


def cmd_run(args) -> int:
    from perf.runner import run_once
    spec = _spec_from_args(args)
    manifest = asyncio.run(run_once(spec, runs_root=args.runs_root))
    print(f"run_id : {manifest['run_id']}")
    print(f"status : {manifest['status']}")
    if manifest["invalid_reasons"]:
        print(f"INVALID: {', '.join(manifest['invalid_reasons'])}")
    print(f"counts : {manifest['counts']}")
    run_dir = Path(args.runs_root) / manifest["created_utc"][:10] / manifest["run_id"]
    print(f"folder : {run_dir}")
    if not args.no_analyze:
        print()
        return cmd_analyze(argparse.Namespace(run=str(run_dir), runs_root=args.runs_root,
                                              json=False, validate=True, force=False))
    return 0


def cmd_observe(args) -> int:
    """Collect while another client (a coding agent) sends the requests; see perf/observe.py."""
    from perf.observe import read_requests
    from perf.runner import Runner
    args.workload = None              # no load of ours; the label names the run instead
    args.set = [*(args.set or []), f"workload.name={json.dumps(args.label)}",
                "workload.warmup_requests=0"]
    spec = _spec_from_args(args)
    runner = Runner(spec, runs_root=args.runs_root)

    async def client_runs() -> list[dict]:
        print(f"PERF_READY {runner.paths.root}", flush=True)
        await asyncio.to_thread(sys.stdin.read)          # EOF: the client is done
        return read_requests(args.requests)

    manifest = asyncio.run(runner.run(external=client_runs))
    print(f"status : {manifest['status']}")
    if manifest["invalid_reasons"]:
        print(f"INVALID: {', '.join(manifest['invalid_reasons'])}")
    print(f"counts : {manifest['counts']}")
    rc = 0
    if not args.no_analyze:
        print()
        rc = cmd_analyze(argparse.Namespace(run=str(runner.paths.root), runs_root=args.runs_root,
                                            json=False, validate=True, force=False))
    print(f"PERF_RUN {runner.paths.root}", flush=True)
    return rc


def cmd_analyze(args) -> int:
    from perf.analysis.run import open_run
    from perf.ingest.validate import validate
    run = open_run(args.run, args.runs_root)
    run.write_derived()
    summary = run.summary(force=getattr(args, "force", False))
    if args.json:
        print(json.dumps(summary, indent=2, default=str))
        return 0

    print(f"=== {summary['run_id']} ===")
    print(f"status: {summary['status']}" +
          (f"  INVALID: {summary['invalid_reasons']}" if summary["invalid_reasons"] else ""))
    if summary.get("metrics_suppressed"):
        print(f"\n{summary['metrics_suppressed']}")
        for w in summary["warnings"]:
            print(f"   {w}")
        return 1
    if summary.get("forced"):
        print("WARNING: --force on an invalid run; these numbers are not trustworthy")
    groups = {
        "latency (client-side ground truth)": ("ttft_", "e2e_", "tpot_", "itl_"),
        "server-side distributions (histogram diffs; percentiles are bucket bounds)": ("server_",),
        "throughput": ("requests_per_s", "output_tokens_per_s", "prompt_tokens_per_s",
                       "mean_output_tokens", "mean_prompt_tokens", "error_rate", "duration_s"),
        "goodput": ("slo_", "goodput_"),
        "kv / cache": ("prefix_cache_hit_rate",),
        "gpu": ("sm_", "pipe_", "dram_", "util_", "power_", "temp_", "clock_", "n_gpus",
                "gpu_source", "bound_by", "throttled", "thr_"),
        "roofline": ("gpu_name", "sku_key", "effective_dtype", "peak_", "tokens_per_s_per_tbps",
                     "output_tokens_per_s_per_gpu"),
        "energy / cost": ("energy_j", "joules_per", "kwh_per", "usd_per"),
        "self-check": ("concurrency_", "littles_"),
    }
    shown: set[str] = set()
    for title, prefixes in groups.items():
        hits = {k: v for k, v in summary["metrics"].items()
                if k.startswith(prefixes) and k not in shown}
        if not hits:
            continue
        shown |= set(hits)
        print(f"\n-- {title}")
        width = max(len(k) for k in hits)
        for k in sorted(hits):
            print(f"   {k:<{width}}  {_fmt(hits[k])}")
    rest = {k: v for k, v in summary["metrics"].items() if k not in shown}
    if rest:
        print("\n-- other")
        for k in sorted(rest):
            print(f"   {k}  {_fmt(rest[k])}")
    if summary["unavailable"]:
        print("\n-- unavailable (stated, not estimated)")
        for k, why in sorted(summary["unavailable"].items()):
            print(f"   {k}: {why}")
    if summary["warnings"]:
        print("\n-- warnings")
        for w in summary["warnings"]:
            print(f"   {w}")

    if args.validate:
        report = validate(run)
        print("\n=== invariants ===")
        print(report.describe())
        return 0 if report.ok else 1
    return 0


def cmd_validate(args) -> int:
    from perf.analysis.run import open_run
    from perf.ingest.validate import validate
    report = validate(open_run(args.run, args.runs_root))
    print(report.describe())
    return 0 if report.ok else 1


def cmd_sweep(args) -> int:
    from perf.runner import run_once
    import dataclasses
    spec = _spec_from_args(args)
    rates = [float(x) for x in args.rates.split(",")] if args.rates else [None]
    concs = [int(x) for x in args.concurrency.split(",")] if args.concurrency else [None]
    results = []
    for rate in rates:
        for conc in concs:
            w = spec.workload
            if rate is not None:
                w = dataclasses.replace(w, request_rate=rate)
            if conc is not None:
                w = dataclasses.replace(w, concurrency=conc)
            cell = dataclasses.replace(spec, workload=w)
            m = asyncio.run(run_once(cell, runs_root=args.runs_root))
            results.append((rate, conc, m))
            print(f"rate={rate} conc={conc} -> {m['run_id']} [{m['status']}]")
    print(f"\n{len(results)} runs; distinct spec hashes: "
          f"{len({m['spec_hash'] for _, _, m in results})}")
    return 0


def cmd_ingest(args) -> int:
    """Rebuild every derived table from raw/ plus the canonical tables."""
    from perf.analysis.run import Run, find_runs, open_run
    targets = ([open_run(args.run, args.runs_root)] if args.run
               else [Run(p) for p in find_runs(args.runs_root)])
    if not targets:
        print(f"no runs under {args.runs_root}")
        return 0
    for run in targets:
        run.write_derived()
        print(f"rebuilt derived tables for {run.run_id}")
    return 0


def cmd_capture_fixtures(args) -> int:
    """Freeze a real server's metric names and bucket edges (Stage 2)."""
    from perf.ingest.fixtures import capture
    snap = capture(args.base_url, args.out_dir)
    print(f"server version     : {snap['server_version']}")
    print(f"metric families    : {len(snap['metric_names'])}")
    print(f"histograms captured: {len(snap['histogram_bucket_edges'])}")
    c = snap["contract"]
    print(f"contract ok        : {c['ok']}")
    if c["missing_required"]:
        print(f"  MISSING REQUIRED : {c['missing_required']}")
    if c["deprecated_seen"]:
        print(f"  DEPRECATED SERVED: {c['deprecated_seen']}")
    print(f"wrote {args.out_dir}/metrics_real.prom and metrics_snapshot.json")
    return 0 if c["ok"] else 1


def cmd_list(args) -> int:
    from perf.analysis.run import find_runs, Run
    runs = find_runs(args.runs_root)
    if not runs:
        print(f"no runs under {args.runs_root}")
        return 0
    for p in runs:
        try:
            m = Run(p).manifest
            flag = "ok " if not m.get("invalid_reasons") else "BAD"
            print(f"{flag} {m['spec_hash']}  {p}")
        except Exception as exc:                            # noqa: BLE001
            print(f"ERR {p}: {exc}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="perf", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    common = dict(config="config", runs_root="runs")

    d = sub.add_parser("doctor", help="what this machine can collect")
    d.set_defaults(func=cmd_doctor)

    mk = sub.add_parser("mock", help="run the fake vLLM server")
    mk.add_argument("--port", type=int, default=8100)
    mk.add_argument("--max-num-seqs", type=int, default=16)
    mk.add_argument("--kv-blocks", type=int, default=2048)
    mk.add_argument("--step-s", type=float, default=0.012)
    mk.add_argument("--prefix-hit-rate", type=float, default=0.35)
    mk.set_defaults(func=cmd_mock)

    for name, fn, helptext in (("run", cmd_run, "measure one run"),
                               ("sweep", cmd_sweep, "measure a grid of runs")):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--config", default="config")
        s.add_argument("--model", default="mock")
        s.add_argument("--workload", default="smoke")
        s.add_argument("--runs-root", default="runs")
        s.add_argument("--base-url")
        s.add_argument("--set", action="append", metavar="section.key=json",
                       help="override a spec field, e.g. --set workload.output_len=256")
        s.add_argument("--no-collect", action="store_true",
                       help="observer-effect A/B: run the load with collectors off")
        if name == "run":
            s.add_argument("--no-analyze", action="store_true")
        else:
            s.add_argument("--rates", help="comma-separated request rates")
            s.add_argument("--concurrency", help="comma-separated concurrency values")
        s.set_defaults(func=fn)

    ob = sub.add_parser("observe", help="collect while another client sends the requests")
    ob.add_argument("--requests", required=True, type=Path,
                    help="JSON lines the client writes, one per model request")
    ob.add_argument("--label", default="agent", help="names the run folder (in place of the workload)")
    ob.add_argument("--config", default="config")
    ob.add_argument("--model", help="model profile in config/models/ (optional)")
    ob.add_argument("--runs-root", default="runs")
    ob.add_argument("--base-url")
    ob.add_argument("--set", action="append", metavar="section.key=json",
                    help="override a spec field, e.g. --set server.model='\"Qwen/Qwen3-4B\"'")
    ob.add_argument("--no-collect", action="store_true")
    ob.add_argument("--no-analyze", action="store_true")
    ob.set_defaults(func=cmd_observe)

    a = sub.add_parser("analyze", help="summarize a run")
    a.add_argument("run", nargs="?")
    a.add_argument("--runs-root", default="runs")
    a.add_argument("--json", action="store_true")
    a.add_argument("--validate", action="store_true")
    a.add_argument("--force", action="store_true",
                   help="print run-level numbers even for an invalid run (debugging)")
    a.set_defaults(func=cmd_analyze)

    v = sub.add_parser("validate", help="check a run's invariants")
    v.add_argument("run", nargs="?")
    v.add_argument("--runs-root", default="runs")
    v.set_defaults(func=cmd_validate)

    ing = sub.add_parser("ingest", help="rebuild derived tables from raw/")
    ing.add_argument("run", nargs="?")
    ing.add_argument("--runs-root", default="runs")
    ing.add_argument("--rebuild", action="store_true",
                     help="accepted for symmetry; ingest always rebuilds")
    ing.set_defaults(func=cmd_ingest)

    cf = sub.add_parser("capture-fixtures",
                        help="freeze a real server's metric names (Stage 2)")
    cf.add_argument("--base-url", default="http://127.0.0.1:8000")
    cf.add_argument("--out-dir", default="tests/data")
    cf.set_defaults(func=cmd_capture_fixtures)

    ls = sub.add_parser("list", help="list runs")
    ls.add_argument("--runs-root", default="runs")
    ls.set_defaults(func=cmd_list)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
