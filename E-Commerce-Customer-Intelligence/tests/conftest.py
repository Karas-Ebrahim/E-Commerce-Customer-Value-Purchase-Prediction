"""Shared fixtures. The reference for every metric is the notebook's own SQL, executed on the same data."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import sql_views  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "sql" / "business questions" / "02_Business_Questions_Olist_SQL.ipynb"


@pytest.fixture(scope="session")
def conn():
    return sql_views.build_connection()


@pytest.fixture(scope="session")
def tables(conn):
    return sql_views.load_tables(conn=conn)


@pytest.fixture(scope="session")
def notebook_sql():
    """{'Q1': sql, ..., 'SUP': sql}: the query of each question, found by its title cell."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    out = {}
    for i, c in enumerate(cells):
        if c["cell_type"] != "markdown":
            continue
        m = re.match(r"### (Question (\d+)|Supporting Question)", "".join(c["source"]))
        if m:
            key = f"Q{m.group(2)}" if m.group(2) else "SUP"
            out[key] = re.search(r'sql = """(.*?)"""', "".join(cells[i + 1]["source"]), re.S).group(1)
    return out


@pytest.fixture(scope="session")
def run_sql(conn, notebook_sql):
    return lambda key: pd.read_sql_query(notebook_sql[key], conn)


def _decimals(series: pd.Series) -> int:
    d = 0
    for v in series.dropna():
        s = repr(float(v))
        if "e" in s:
            continue
        d = max(d, len(s.split(".")[1].rstrip("0")))
    return d


def assert_matches_sql(sql_df: pd.DataFrame, mine: pd.DataFrame, key, columns=None):
    """Join on `key`, then compare every column within the rounding that the SQL applied (ROUND(x, d))."""
    key = [key] if isinstance(key, str) else list(key)
    columns = columns or [c for c in sql_df.columns if c not in key and c in mine.columns]
    assert columns, "no columns to compare"
    m = sql_df.merge(mine, on=key, how="left", suffixes=("_sql", "_py"), indicator=True)
    assert (m["_merge"] == "both").all(), f"rows missing in the dashboard result: {m[m['_merge'] != 'both'][key].values.tolist()}"
    for c in columns:
        if not pd.api.types.is_numeric_dtype(m[f"{c}_sql"]):          # text column: must be identical
            assert (m[f"{c}_sql"] == m[f"{c}_py"]).all(), f"{c}: text mismatch"
            continue
        a, b = m[f"{c}_sql"].astype(float), m[f"{c}_py"].astype(float)
        tol = 0.5 * 10 ** -_decimals(a) + 1e-9
        both_nan = a.isna() & b.isna()
        ok = both_nan | (np.abs(a - b) <= tol)
        assert ok.all(), f"{c}: mismatch\n{m.loc[~ok, key + [f'{c}_sql', f'{c}_py']].head()}"
    return len(m)
