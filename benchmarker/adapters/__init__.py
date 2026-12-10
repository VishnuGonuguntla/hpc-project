"""Benchmark adapters. To add a benchmark, implement adapters.base.Benchmark and register it here."""
from adapters.base import Benchmark, Prompt
from adapters.pareval import ParEval

BENCHMARKS: dict[str, type[Benchmark]] = {
    ParEval.name: ParEval,
}

__all__ = ["BENCHMARKS", "Benchmark", "Prompt"]
