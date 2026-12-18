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


def test_nan_in_int_column_is_null():
    """A grid bin without a GPU sample: via a DataFrame its int column holds NaN."""
    import pandas as pd
    rows = pd.DataFrame([{"run_id": "r", "t_unix": 0.0, "mem_used_bytes_max": 5},
                         {"run_id": "r", "t_unix": 1.0}]).to_dict("records")
    col = to_table(rows, schema.GRID).column("mem_used_bytes_max").to_pylist()
    assert col == [5, None]


def test_grid_without_measure_window():
    import pandas as pd
    from perf.analysis.align import to_grid
    req = pd.DataFrame({"t_send_unix": [0.0, 0.5], "t_last_token_unix": [0.4, 0.9],
                        "success": [True, True]})
    grid = to_grid(req, pd.DataFrame(), pd.DataFrame(), "r")
    assert grid.phase.isna().all()
