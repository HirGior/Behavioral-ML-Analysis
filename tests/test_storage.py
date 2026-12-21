import csv
from concurrent.futures import ThreadPoolExecutor
import os

import pytest

from src.storage import Session


VALUES = (.1, .08, -.02) * 10 + (.1,)
HEADER = (
    "subject,sessionIndex,rep,H.period,DD.period.t,UD.period.t,H.t,DD.t.i,UD.t.i,"
    "H.i,DD.i.e,UD.i.e,H.e,DD.e.five,UD.e.five,H.five,DD.five.Shift.r,"
    "UD.five.Shift.r,H.Shift.r,DD.Shift.r.o,UD.Shift.r.o,H.o,DD.o.a,UD.o.a,"
    "H.a,DD.a.n,UD.a.n,H.n,DD.n.l,UD.n.l,H.l,DD.l.Return,UD.l.Return,H.Return"
)


def test_csv_header_and_numeric_roundtrip(tmp_path):
    session = Session(5, tmp_path)
    session.save(1, VALUES)
    with session.path.open(encoding="utf-8", newline="") as src:
        header, row = csv.reader(src)
    assert header == HEADER.split(",")
    assert len(header) == len(row) == 34
    assert row[:3] == ["v005", "1", "1"]
    assert tuple(map(float, row[3:])) == VALUES


def test_next_session_is_per_subject(tmp_path):
    first = Session(1, tmp_path)
    first.save(1, VALUES)
    assert Session(2, tmp_path).index == 1
    assert Session(1, tmp_path).index == 2


def test_simultaneous_sessions_get_distinct_numbers(tmp_path):
    with ThreadPoolExecutor(4) as executor:
        indices = executor.map(lambda _: Session(1, tmp_path).index, range(4))
    assert sorted(indices) == [1, 2, 3, 4]


@pytest.mark.parametrize("rep", [0, 1, 3, 21])
def test_duplicate_or_out_of_order_rep_is_rejected(tmp_path, rep):
    session = Session(1, tmp_path)
    session.save(1, VALUES)
    before = session.path.read_bytes()
    with pytest.raises(ValueError):
        session.save(rep, VALUES)
    assert session.path.read_bytes() == before


def test_failed_commit_can_be_retried(tmp_path, monkeypatch):
    session = Session(1, tmp_path)
    session.save(1, VALUES)
    before = session.path.read_bytes()
    def fail(*args):
        raise OSError("file busy")
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            session.save(2, VALUES)
    assert session.path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [session.path]
    session.save(2, VALUES)
    assert session.count == 2
