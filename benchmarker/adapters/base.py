"""What every benchmark adapter provides to load_prompts.py and evaluate.py."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from bench_io import ModelOutput


@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    prompt: str


class Benchmark(ABC):
    #: name used on the command line, e.g. "pareval"
    name: str
    #: sampling parameters for this benchmark; only n_samples is overridable
    #: on the command line
    default_sampling: dict = {"max_tokens": 1024, "temperature": 0.0, "top_p": 1.0,
                              "n_samples": 1}

    @abstractmethod
    def load_prompts(self) -> list[Prompt]:
        """Return the prompts to run. prompt_id must be unique and stable across runs."""

    @abstractmethod
    def evaluate(self, outputs: list[ModelOutput], work_dir: Path) -> dict:
        """Score the model outputs and return the content of evaluation.json.

        Must contain "benchmark", "summary" (n_prompts, n_samples, n_pass, n_fail,
        n_errors, metrics) and "results" (one entry per output with prompt_id,
        sample_idx, status "pass", "fail" or "error", and details); see README.md.
        work_dir is for intermediate files the benchmark wants to keep.
        """
