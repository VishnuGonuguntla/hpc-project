"""Score model_output.jsonl with a benchmark and write evaluation.json.

Usage:
    python evaluate.py <benchmark> --outputs <model_output.jsonl> --out <evaluation.json>

    python evaluate.py pareval --outputs run/model_output.jsonl --out run/evaluation.json

Intermediate files of the benchmark (for ParEval: pareval_input.json and
pareval_results.json) are written next to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from adapters import BENCHMARKS
from bench_io import BenchIOFormatError, read_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score model_output.jsonl with a benchmark.")
    sub = parser.add_subparsers(dest="benchmark", required=True, metavar="benchmark",
                                help=", ".join(BENCHMARKS))
    for name, cls in BENCHMARKS.items():
        p = sub.add_parser(name, help=f"evaluate {name} outputs")
        p.add_argument("--outputs", type=Path, required=True, help="model_output.jsonl")
        p.add_argument("--out", type=Path, required=True, help="evaluation.json to write")
        p.set_defaults(bench=cls())
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        outputs = read_outputs(args.outputs)
        if not outputs:
            raise ValueError(f"{args.outputs} contains no outputs")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        evaluation = args.bench.evaluate(outputs, work_dir=args.out.parent)
    except subprocess.CalledProcessError as exc:
        print(f"error: evaluation step failed with exit code {exc.returncode}", file=sys.stderr)
        return 1
    except (OSError, ValueError, BenchIOFormatError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    os.replace(tmp, args.out)

    s = evaluation["summary"]
    print(f"{s['n_samples']} samples of {s['n_prompts']} prompts: "
          f"{s['n_pass']} pass, {s['n_fail']} fail, {s['n_errors']} error")
    for key, value in s["metrics"].items():
        if isinstance(value, float):
            print(f"  {key}: {value:.3f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
