"""Write a benchmark's prompts as prompts_input.jsonl (see README.md).

Usage:
    python load_prompts.py <benchmark> --out <file> [options]

    python load_prompts.py pareval --out run/prompts_input.jsonl              # benchmark defaults
    python load_prompts.py pareval --out run/smoke.jsonl --max-prompts 5 --n-samples 1

Sampling parameters (max_tokens, temperature, top_p, n_samples) come from the benchmark
adapter. Only n_samples can be overridden, e.g. for a quick test run.

Each output line holds one prompt with its sampling parameters:
    {"prompt_id": "...", "prompt": "...", "max_tokens": 1024, "temperature": 0.2,
     "top_p": 0.95, "n_samples": 50}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from adapters import BENCHMARKS, Prompt


def to_records(prompts: list[Prompt], *, max_tokens: int, temperature: float, top_p: float,
               n_samples: int) -> list[dict]:
    seen: set[str] = set()
    records = []
    for p in prompts:
        if p.prompt_id in seen:
            raise ValueError(f"duplicate prompt_id {p.prompt_id!r}")
        seen.add(p.prompt_id)
        records.append({"prompt_id": p.prompt_id, "prompt": p.prompt,
                        "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p,
                        "n_samples": n_samples})
    return records


def write_jsonl(records: list[dict], out: Path) -> None:
    """Write via a temp file so a crash never leaves a half-written prompts file.
    An existing file is overwritten."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write a benchmark's prompts as prompts_input.jsonl.")
    sub = parser.add_subparsers(dest="benchmark", required=True, metavar="benchmark",
                                help=", ".join(BENCHMARKS))
    for name, cls in BENCHMARKS.items():
        bench = cls()
        s = bench.default_sampling
        p = sub.add_parser(name, help=f"{name} prompts")
        p.add_argument("--out", type=Path, required=True, help="output file (prompts_input.jsonl)")
        p.add_argument("--max-prompts", type=int, help="keep only the first N prompts (for test runs)")
        p.add_argument("--n-samples", type=int, default=s["n_samples"],
                       help=f"samples per prompt (default for {name}: {s['n_samples']})")
        p.set_defaults(bench=bench)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        prompts = args.bench.load_prompts()
        if args.max_prompts is not None:
            prompts = prompts[:args.max_prompts]
        if not prompts:
            raise ValueError("no prompts to write")
        s = args.bench.default_sampling
        records = to_records(prompts, max_tokens=s["max_tokens"], temperature=s["temperature"],
                             top_p=s["top_p"], n_samples=args.n_samples)
        write_jsonl(records, args.out)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"wrote {len(records)} {args.benchmark} prompts "
          f"({len(records) * args.n_samples} requests) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
