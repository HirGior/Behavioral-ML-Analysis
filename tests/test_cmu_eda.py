import csv
from decimal import Decimal

import pandas as pd
import pytest

from src.cmu_eda import (CSV_PATH, DATA_DIR, OFFICIAL_MD5, analyze, compare_volunteers,
                         obtain, read_table, verify)
from src.storage import COLUMNS


@pytest.fixture(scope="module")
def original():
    if not CSV_PATH.is_file():
        pytest.skip("Офлайн-проверка CMU требует оригинального CSV (--download).")
    assert verify(CSV_PATH.read_bytes()) == OFFICIAL_MD5
    return read_table(CSV_PATH)


@pytest.fixture(scope="module")
def real_sample():
    available = [CSV_PATH, *sorted(DATA_DIR.glob("*.csv"))]
    for path in available:
        if path.is_file():
            return read_table(path).head(8)
    pytest.skip("Требуется локальная таблица с реальными измерениями.")


def test_original_schema_and_balance(original):
    assert original.shape == (20400, 34)
    assert tuple(original.columns) == COLUMNS
    assert original.subject.nunique() == 51
    grouped = original.groupby(["subject", "sessionIndex"])
    assert grouped.ngroups == 408
    assert grouped.size().eq(50).all()
    assert sorted(original.rep.unique()) == list(range(1, 51))


def test_all_original_intervals(original):
    summary, tables = analyze(original)
    assert summary["identity_checks"] == 204000
    assert summary["identity_violations"] == 0
    assert summary["negative_ud"] == (original.filter(like="UD.") < 0).sum().sum()
    assert summary["negative_ud"] > 0
    assert tables["features"].shape == (31, 5)
    assert tables["correlations"].shape == (31, 31)
    assert tables["families"].loc["H", "count"] == 20400 * 11


def test_decimal_identity_in_original_csv(original):
    """Cross-check pandas calculations directly on the published decimal text."""
    with CSV_PATH.open(encoding="ascii", newline="") as src:
        rows = csv.reader(src)
        assert tuple(next(rows)) == COLUMNS
        checked = 0
        for row in rows:
            values = list(map(Decimal, row[3:]))
            for i in range(0, len(values) - 1, 3):
                hold, dd, ud = values[i:i + 3]
                assert dd == hold + ud
                checked += 1
    assert checked == len(original) * 10


def test_quality_checks_on_repeated_real_row(real_sample):
    repeated = pd.concat([real_sample, real_sample.iloc[[0]]], ignore_index=True)
    summary, tables = analyze(repeated)
    assert summary["duplicate_rows"] == summary["duplicate_attempt_ids"] == 1
    assert summary["missing_values"] == 0
    assert tables["features"].loc["H.Return", "std"] == pytest.approx(repeated["H.Return"].std())
    assert tables["families"].loc["UD", "min"] == repeated.filter(like="UD.").min().min()


def test_volunteer_comparison_checks_order(tmp_path, real_sample):
    real_sample.to_csv(tmp_path / "correct.csv", index=False)
    real_sample[real_sample.columns[::-1]].to_csv(tmp_path / "reordered.csv", index=False)
    first, second = compare_volunteers(tmp_path)
    assert first["compatible"] and first["rows"] == len(real_sample)
    assert not second["compatible"]


def test_existing_nonoriginal_csv_is_preserved(tmp_path, real_sample):
    path = tmp_path / CSV_PATH.name
    real_sample.to_csv(path, index=False)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="MD5"):
        obtain(path)
    assert path.read_bytes() == before
