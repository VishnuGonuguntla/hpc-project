"""Minimal Prometheus text-format parser.

Only what `/metrics` actually serves: ``# TYPE``/``# HELP`` lines, samples with
optional labels, and the ``+Inf``/``NaN`` spellings. Deliberately not a general
implementation -- it returns flat tuples that go straight into the long-format
``server_samples`` table.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

#: Suffix -> `kind` column value for histogram component series.
_HIST_SUFFIX = {"_bucket": "histogram_bucket", "_sum": "histogram_sum", "_count": "histogram_count"}


@dataclass(frozen=True)
class Sample:
    name: str                   # full series name, incl. _bucket/_sum/_count
    base: str                   # metric family name, suffix stripped
    kind: str                   # gauge|counter|histogram_bucket|histogram_sum|histogram_count|unknown
    labels: dict[str, str]
    value: float

    @property
    def le(self) -> float | None:
        raw = self.labels.get("le")
        if raw is None:
            return None
        return math.inf if raw in ("+Inf", "Inf", "inf") else float(raw)


def _parse_value(raw: str) -> float:
    if raw in ("+Inf", "Inf"):
        return math.inf
    if raw == "-Inf":
        return -math.inf
    if raw == "NaN":
        return math.nan
    return float(raw)


def _parse_labels(blob: str) -> dict[str, str]:
    """Parse the inside of ``{...}``. Handles escaped quotes and commas in values."""
    out: dict[str, str] = {}
    i, n = 0, len(blob)
    while i < n:
        eq = blob.find("=", i)
        if eq == -1:
            break
        key = blob[i:eq].strip().strip(",").strip()
        j = blob.find('"', eq)
        if j == -1:
            break
        buf, j = [], j + 1
        while j < n:
            c = blob[j]
            if c == "\\" and j + 1 < n:
                nxt = blob[j + 1]
                buf.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(nxt, nxt))
                j += 2
                continue
            if c == '"':
                break
            buf.append(c)
            j += 1
        out[key] = "".join(buf)
        i = j + 1
        while i < n and blob[i] in ", ":
            i += 1
    return out


def parse(text: str) -> Iterator[Sample]:
    """Yield a :class:`Sample` per data line. Comments set the declared type."""
    declared: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line.split(None, 3)
            if len(parts) >= 4 and parts[1] == "TYPE":
                declared[parts[2]] = parts[3].strip()
            continue
        if "{" in line:
            name, rest = line.split("{", 1)
            blob, _, tail = rest.rpartition("}")
            labels = _parse_labels(blob)
            value_part = tail
        else:
            name, _, value_part = line.partition(" ")
            labels = {}
        name = name.strip()
        fields = value_part.split()
        if not fields:
            continue
        try:
            value = _parse_value(fields[0])
        except ValueError:
            continue

        base, kind = name, declared.get(name, "unknown")
        for suffix, hist_kind in _HIST_SUFFIX.items():
            if name.endswith(suffix) and declared.get(name[: -len(suffix)]) == "histogram":
                base, kind = name[: -len(suffix)], hist_kind
                break
        else:
            if kind == "unknown" and name.endswith("_total"):
                kind = "counter"
        yield Sample(name=name, base=base, kind=kind, labels=labels, value=value)


def histogram_buckets(samples: list[Sample], metric: str) -> dict[float, float]:
    """Cumulative bucket counts for one histogram family, keyed by ``le``."""
    out: dict[float, float] = {}
    for s in samples:
        if s.base == metric and s.kind == "histogram_bucket" and s.le is not None:
            out[s.le] = s.value
    return dict(sorted(out.items()))


def scalar(samples: list[Sample], name: str) -> float | None:
    """Value of an unlabelled (or single-series) gauge/counter, else None."""
    for s in samples:
        if s.name == name:
            return s.value
    return None
