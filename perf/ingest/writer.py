"""Schema-enforced Parquet writing.

Every table goes through here so a column can never drift from
``perf.ingest.schema``. Rows are plain dicts; missing keys become nulls, and an
*extra* key is an error rather than a silently dropped column.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

COMPRESSION = "zstd"
ROW_GROUP = 128_000


class SchemaMismatch(ValueError):
    pass


def to_table(rows: Sequence[dict], schema: pa.Schema) -> pa.Table:
    names = set(schema.names)
    for row in rows:
        extra = set(row) - names
        if extra:
            raise SchemaMismatch(f"unknown column(s) {sorted(extra)} for schema {schema.names}")
    cols = {}
    for field in schema:
        values = [row.get(field.name) for row in rows]
        if not pa.types.is_floating(field.type):
            # rows that came through a DataFrame carry NaN where a key was missing; in a
            # non-float column that is a null, and pyarrow refuses to convert NaN to int
            values = [None if isinstance(v, float) and math.isnan(v) else v for v in values]
        cols[field.name] = pa.array(values, type=field.type)
    return pa.table(cols, schema=schema)


def write(path: Path | str, rows: Iterable[dict], schema: pa.Schema) -> Path:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = to_table(rows, schema)
    pq.write_table(table, path, compression=COMPRESSION, row_group_size=ROW_GROUP)
    return path


def read(path: Path | str) -> pa.Table:
    return pq.read_table(path)
