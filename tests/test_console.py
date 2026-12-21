import ctypes as ct
from ctypes import wintypes as wt
import os

import pytest

from src import console


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows console ABI")


def fake_console():
    reader = console.Console.__new__(console.Console)
    reader.handle = 123
    reader.window = 456
    reader.foreground = lambda: reader.window
    return reader


def supply(reader, record):
    reader.wait = lambda handle, ms: 0
    def read(handle, output, size, count):
        assert handle == reader.handle and size == 1
        ct.memmove(output, ct.byref(record), ct.sizeof(record))
        ct.cast(count, ct.POINTER(wt.DWORD))[0] = 1
        return True
    reader.read = read


@pytest.mark.parametrize(("char", "down", "retained"),
                         [("R", 1, "R"), ("z", 1, ""), ("r", 0, "")])
def test_native_record_decoding(monkeypatch, char, down, retained):
    reader = fake_console()
    record = console._Record()
    record.kind = 1
    record.event.key = console._KeyRecord(down, 1, ord(char.upper()), 19, char, 0)
    supply(reader, record)
    monkeypatch.setattr(console, "perf_counter_ns", lambda: 25_000)
    assert reader.next_key() == console.Key(ord(char.upper()), bool(down), 25_000, retained)


@pytest.mark.parametrize(("vk", "flags"), [(console.ESC, 0), (ord("C"), 0x08)])
def test_exit_keys(vk, flags):
    reader = fake_console()
    record = console._Record()
    record.kind = 1
    record.event.key = console._KeyRecord(1, 1, vk, 0, "\0", flags)
    supply(reader, record)
    with pytest.raises(KeyboardInterrupt):
        reader.next_key()


def test_focus_loss_rejects_pending_input():
    reader = fake_console()
    reader.foreground = lambda: 789
    with pytest.raises(console.ConsoleError):
        reader.next_key()
    reader.foreground = lambda: reader.window
    record = console._Record()
    record.kind = 0x10
    record.event.focus = False
    supply(reader, record)
    with pytest.raises(console.ConsoleError):
        reader.next_key()


def test_deadline_expires_without_a_release(monkeypatch):
    reader = fake_console()
    reader.wait = lambda handle, ms: 258
    ticks = iter([1_000_000, 12_000_000])
    monkeypatch.setattr(console, "perf_counter_ns", lambda: next(ticks))
    with pytest.raises(console.ConsoleError):
        reader.next_key(deadline=10_000_000)


def test_original_console_mode_restored_on_exit():
    reader = fake_console()
    modes = []
    def get_mode(handle, output):
        ct.cast(output, ct.POINTER(wt.DWORD))[0] = 0x247
        return True
    reader.get_mode = get_mode
    def set_mode(handle, mode):
        modes.append(mode)
        return True
    reader.set_mode = set_mode
    reader.flush = lambda handle: True
    with pytest.raises(KeyboardInterrupt), reader.capture():
        raise KeyboardInterrupt
    assert modes == [0x80, 0x247]
