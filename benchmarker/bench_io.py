"""Read prompts_input.jsonl and write model_output.jsonl for perf (see README.md).
Standard library only.

    from bench_io import BenchIO

    with BenchIO("prompts_input.jsonl", "model_output.jsonl") as bio:
        print(bio.total)                 # number of requests (sum of n_samples)
        for req in bio.requests():       # one PromptRequest per sample
            text = send(req.prompt, max_tokens=req.max_tokens,
                        temperature=req.temperature, top_p=req.top_p)
            bio.write(req, output_text=text, finish_reason="stop",
                      prompt_tokens=187, output_tokens=412)
            # on failure: bio.write(req, output_text=None, error="http 503")
    # on close, every request without an output is written with error "not_sent"

    # evaluation side: read model_output.jsonl back
    from bench_io import read_outputs
    for out in read_outputs("model_output.jsonl"):   # list[ModelOutput]
        ...
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

NOT_SENT = "not_sent"


class BenchIOFormatError(ValueError):
    """The prompts file does not match the format in README.md."""


class UnknownRequestError(ValueError):
    """write() got a request that is not in the prompts file."""


class DuplicateOutputError(ValueError):
    """write() was called twice for the same (prompt_id, sample_idx)."""


@dataclass(frozen=True)
class PromptRequest:
    """One request to send to the model: one sample of one prompt."""
    prompt_id: str
    sample_idx: int      # 0 ... n_samples-1
    prompt: str
    max_tokens: int
    temperature: float
    top_p: float


@dataclass(frozen=True)
class ModelOutput:
    """One line of model_output.jsonl, as read back by an evaluation."""
    prompt_id: str
    sample_idx: int
    output_text: str | None      # None if the request failed
    finish_reason: str | None
    prompt_tokens: int | None
    output_tokens: int | None
    error: str | None            # None on success


@dataclass(frozen=True)
class _PromptRecord:
    prompt_id: str
    prompt: str
    max_tokens: int
    temperature: float
    top_p: float
    n_samples: int


class BenchIO:
    def __init__(self, prompts_path: str | Path, output_path: str | Path):
        """Read and validate the whole prompts file, then create the output file
        (an existing file is overwritten). Raises BenchIOFormatError if the prompts
        file is invalid; in that case no output file is created."""
        self.prompts_path = Path(prompts_path)
        self.output_path = Path(output_path)
        self._records = _read_prompts(self.prompts_path)
        self._n_samples = {r.prompt_id: r.n_samples for r in self._records}
        self._written: set[tuple[str, int]] = set()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._out = open(self.output_path, "w", encoding="utf-8", newline="\n")

    # --- reading ------------------------------------------------------------
    @property
    def total(self) -> int:
        """Number of requests requests() yields: the sum of n_samples over all prompts."""
        return sum(r.n_samples for r in self._records)

    def requests(self) -> Iterator[PromptRequest]:
        """Yield one PromptRequest per sample, in file order; the samples of a prompt in
        sample_idx order. Every call starts again from the beginning."""
        for r in self._records:
            for i in range(r.n_samples):
                yield PromptRequest(prompt_id=r.prompt_id, sample_idx=i, prompt=r.prompt,
                                    max_tokens=r.max_tokens, temperature=r.temperature,
                                    top_p=r.top_p)

    # --- writing ------------------------------------------------------------
    def write(self, req: PromptRequest, *, output_text: str | None,
              finish_reason: str | None = None, prompt_tokens: int | None = None,
              output_tokens: int | None = None, error: str | None = None) -> None:
        """Append the output for req to the output file straight away.

        On success pass output_text; on failure pass output_text=None and error.
        Calls may come in any order, but only once per request.
        """
        if self._out.closed:
            raise ValueError("write() after close()")
        key = (req.prompt_id, req.sample_idx)
        n = self._n_samples.get(req.prompt_id)
        if n is None or not 0 <= req.sample_idx < n:
            raise UnknownRequestError(f"{key} is not in {self.prompts_path}")
        if key in self._written:
            raise DuplicateOutputError(f"output for {key} was already written")
        if error is None and output_text is None:
            raise ValueError("pass output_text, or error if the request failed")
        self._write_line(req.prompt_id, req.sample_idx, output_text, finish_reason,
                         prompt_tokens, output_tokens, error)

    def close(self) -> None:
        """Write an error line ("not_sent") for every request without an output, then
        close the output file. Safe to call more than once."""
        if self._out.closed:
            return
        for r in self._records:
            for i in range(r.n_samples):
                if (r.prompt_id, i) not in self._written:
                    self._write_line(r.prompt_id, i, None, None, None, None, NOT_SENT)
        self._out.close()

    def __enter__(self) -> BenchIO:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _write_line(self, prompt_id: str, sample_idx: int, output_text, finish_reason,
                    prompt_tokens, output_tokens, error) -> None:
        line = {"prompt_id": prompt_id, "sample_idx": sample_idx,
                "output_text": output_text, "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
                "error": error}
        self._out.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._out.flush()           # a crash keeps every line written so far
        self._written.add((prompt_id, sample_idx))


def read_outputs(path: str | Path) -> list[ModelOutput]:
    """Read model_output.jsonl. Raises BenchIOFormatError if a line is invalid or a
    (prompt_id, sample_idx) occurs twice."""
    path = Path(path)
    outputs: list[ModelOutput] = []
    seen: set[tuple[str, int]] = set()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            where = f"{path}:{lineno}"
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BenchIOFormatError(f"{where}: invalid JSON ({exc.msg})") from None
            if not isinstance(data, dict):
                raise BenchIOFormatError(f"{where}: expected a JSON object")
            out = ModelOutput(
                prompt_id=_get(data, "prompt_id", str, where),
                sample_idx=_get(data, "sample_idx", int, where),
                output_text=_get(data, "output_text", (str, type(None)), where),
                finish_reason=_get(data, "finish_reason", (str, type(None)), where),
                prompt_tokens=_get(data, "prompt_tokens", (int, type(None)), where),
                output_tokens=_get(data, "output_tokens", (int, type(None)), where),
                error=_get(data, "error", (str, type(None)), where),
            )
            key = (out.prompt_id, out.sample_idx)
            if key in seen:
                raise BenchIOFormatError(f"{where}: duplicate output for {key}")
            if out.output_text is None and out.error is None:
                raise BenchIOFormatError(f"{where}: output_text and error are both null")
            seen.add(key)
            outputs.append(out)
    return outputs


def _read_prompts(path: Path) -> list[_PromptRecord]:
    records: list[_PromptRecord] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            where = f"{path}:{lineno}"
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BenchIOFormatError(f"{where}: invalid JSON ({exc.msg})") from None
            if not isinstance(data, dict):
                raise BenchIOFormatError(f"{where}: expected a JSON object")

            rec = _PromptRecord(
                prompt_id=_get(data, "prompt_id", str, where),
                prompt=_get(data, "prompt", str, where),
                max_tokens=_get(data, "max_tokens", int, where),
                temperature=float(_get(data, "temperature", (int, float), where)),
                top_p=float(_get(data, "top_p", (int, float), where)),
                n_samples=_get(data, "n_samples", int, where),
            )
            if rec.prompt_id in seen:
                raise BenchIOFormatError(f"{where}: duplicate prompt_id {rec.prompt_id!r}")
            if rec.max_tokens < 1:
                raise BenchIOFormatError(f"{where}: max_tokens must be >= 1")
            if rec.n_samples < 1:
                raise BenchIOFormatError(f"{where}: n_samples must be >= 1")
            seen.add(rec.prompt_id)
            records.append(rec)

    if not records:
        raise BenchIOFormatError(f"{path}: no prompts")
    return records


def _get(data: dict, key: str, types, where: str):
    if key not in data:
        raise BenchIOFormatError(f"{where}: missing field {key!r}")
    value = data[key]
    # bool is a subclass of int, but true/false is never a valid number here
    if isinstance(value, bool) or not isinstance(value, types):
        raise BenchIOFormatError(f"{where}: field {key!r} has the wrong type "
                                 f"({type(value).__name__})")
    return value
