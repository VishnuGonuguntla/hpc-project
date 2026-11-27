"""Round-trip every schema. Catches dtype drift forever."""
import pyarrow.parquet as pq
import pytest

from perf.ingest import schema
from perf.ingest.writer import SchemaMismatch, to_table, write


@pytest.mark.parametrize("name", sorted(schema.ALL))
def test_empty_roundtrip(name, tmp_path):
    s = schema.ALL[name]
    path = write(tmp_path / f"{name}.parquet", [], s)
    assert pq.read_table(path).schema.equals(s)


@pytest.mark.parametrize("name", sorted(schema.ALL))
def test_null_row_roundtrip(name, tmp_path):
    """A row of all-nulls must survive: every column is nullable in practice."""
    s = schema.ALL[name]
    path = write(tmp_path / f"{name}.parquet", [{}], s)
    table = pq.read_table(path)
    assert table.num_rows == 1
    assert table.schema.equals(s)


def test_unknown_column_is_an_error():
    with pytest.raises(SchemaMismatch):
        to_table([{"run_id": "r", "not_a_real_column": 1}], schema.REQUESTS)


def test_list_column_survives(tmp_path):
    rows = [{"run_id": "r", "request_id": "a", "itl_s": [0.01, 0.02, 0.03]}]
    path = write(tmp_path / "r.parquet", rows, schema.REQUESTS)
    back = pq.read_table(path).to_pylist()
    assert list(back[0]["itl_s"]) == [0.01, 0.02, 0.03]
