import csv
import ctypes
import os

import pytest

from src.console import (BACKSPACE, ENTER, SHIFT, ConsoleError, Key, _Record,
                         verify_releases)
from src.experiment import Attempt, collect
from src.features import PHRASE
from src.storage import Session


def sequence():
    events = []
    for i, char in enumerate(PHRASE + "\r"):
        vk = ord(char.upper())
        t = i * 100_000_000
        # Release L after Enter to check physical pairing across positions.
        hold = 350_000_000 if char == "l" else 140_000_000
        events.extend((Key(vk, True, t, char, flags=SHIFT if char == "R" else 0),
                       Key(vk, False, t + hold)))
    events.extend((Key(0x10, True, 490_000_000), Key(0x10, False, 610_000_000)))
    return sorted(events, key=lambda event: event.ns)


def test_correct_phrase_shift_and_overlaps():
    attempt = Attempt()
    events = sequence()
    for event in events[:-1]:
        assert not attempt.feed(event)
    assert attempt.feed(events[-1])
    assert attempt.result().duration == pytest.approx(1.25)
    assert attempt.result().seconds[:3] == pytest.approx((.14, .1, -.04))


@pytest.mark.parametrize("extra", [
    Key(ord("X"), True, 1, "x"), Key(BACKSPACE, True, 1),
    Key(ord("."), True, 1, "."), Key(ord("T"), True, 1, "t", repeat=2),
    Key(ord("T"), True, 1, "t", flags=0x08), Key(ENTER, True, 1),
    Key(0xE7, True, 1, "t"),
])
def test_errors_never_produce_measurements(extra):
    events = sequence()
    events.insert(1, extra)
    attempt = Attempt()
    assert any(attempt.feed(event) for event in events)
    with pytest.raises(ValueError):
        attempt.result()


def test_missing_release_is_never_filled_in():
    attempt = Attempt()
    for event in sequence():
        if event.down or event.vk != ord("T"):
            assert not attempt.feed(event)
    assert attempt.deadline is not None
    with pytest.raises(ValueError):
        attempt.result()


def test_shift_required_for_uppercase_r():
    attempt = Attempt()
    for key in sequence():
        if key.char == "R":
            key = Key(key.vk, True, key.ns, "R")
        if attempt.feed(key):
            break
    assert attempt.invalid


def test_probe_accepts_distinct_release():
    events = iter([Key(190, True, 0, "."), Key(190, True, 300_000_000, ".", repeat=2),
                   Key(190, False, 500_000_000)])
    verify_releases(lambda deadline=None: next(events))


def test_probe_rejects_immediate_release():
    events = iter([Key(190, True, 0, "."), Key(190, False, 10_000)])
    with pytest.raises(ConsoleError):
        verify_releases(lambda deadline=None: next(events))


def test_probe_missing_release_sets_deadline():
    def read_key(deadline=None):
        if deadline is None:
            return Key(190, True, 100, ".")
        assert deadline == 4_000_000_100
        raise ConsoleError("timeout")
    with pytest.raises(ConsoleError, match="timeout"):
        verify_releases(read_key)


def test_session_retries_then_completes(tmp_path):
    session = Session(1, tmp_path)
    bad = [Key(BACKSPACE, True, 0), Key(ENTER, True, 1), Key(ENTER, False, 2)]
    events = iter(bad + sequence() * 20)
    collect(session, lambda deadline: next(events), lambda: None)
    with session.path.open(newline="") as src:
        rows = list(csv.DictReader(src))
    assert [int(r["rep"]) for r in rows] == list(range(1, 21))
    assert all(r["subject"] == "v001" and r["sessionIndex"] == "1" for r in rows)


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, ConsoleError])
def test_interruption_preserves_only_completed_rows(tmp_path, interruption):
    events = iter(sequence() + sequence()[:3])
    def read_key(deadline):
        event = next(events, None)
        if event is None:
            raise interruption
        return event
    session = Session(2, tmp_path)
    with pytest.raises(interruption):
        collect(session, read_key, lambda: None)
    with session.path.open(newline="") as src:
        assert len(list(csv.DictReader(src))) == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows console ABI")
def test_windows_input_record_layout():
    assert ctypes.sizeof(_Record) == 20
    assert _Record.event.offset == 4
