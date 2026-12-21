"""Foreground Windows console input. No hooks or asynchronous key polling."""

import ctypes as ct
from ctypes import wintypes as wt
from contextlib import contextmanager
from dataclasses import dataclass
import os
import sys
from time import perf_counter_ns

from .features import PHRASE

ENTER, ESC, BACKSPACE = 0x0D, 0x1B, 0x08
MODIFIERS = {0x10, 0x11, 0x12, 0x14, 0x5B, 0x5C, *range(0xA0, 0xA6)}
SHIFT, CTRL_ALT = 0x10, 0x0F
TERMINAL_HINT = "Откройте отдельное окно Windows Console Host (conhost.exe) и повторите запуск."


class ConsoleError(RuntimeError):
    pass


@dataclass(frozen=True)
class Key:
    vk: int
    down: bool
    ns: int
    char: str = ""
    repeat: int = 1
    flags: int = 0


class _KeyRecord(ct.Structure):
    _fields_ = [("down", wt.BOOL), ("repeat", wt.WORD), ("vk", wt.WORD),
                ("scan", wt.WORD), ("char", wt.WCHAR), ("flags", wt.DWORD)]


class _Event(ct.Union):
    _fields_ = [("key", _KeyRecord), ("focus", wt.BOOL), ("raw", ct.c_byte * 16)]


class _Record(ct.Structure):
    _fields_ = [("kind", wt.WORD), ("event", _Event)]


def _api(dll, name, result, *args):
    func = getattr(dll, name)
    func.argtypes = args
    func.restype = result
    return func


class Console:
    def __init__(self):
        if os.name != "nt" or not sys.stdin.isatty() or not sys.stdout.isatty():
            raise ConsoleError(TERMINAL_HINT)
        import msvcrt

        kernel = ct.WinDLL("kernel32", use_last_error=True)
        user = ct.WinDLL("user32", use_last_error=True)
        self.handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        self.window = _api(kernel, "GetConsoleWindow", wt.HWND)()
        self.foreground = _api(user, "GetForegroundWindow", wt.HWND)
        self.check_focus()
        self.get_mode = _api(kernel, "GetConsoleMode", wt.BOOL, wt.HANDLE, ct.POINTER(wt.DWORD))
        self.set_mode = _api(kernel, "SetConsoleMode", wt.BOOL, wt.HANDLE, wt.DWORD)
        self.flush = _api(kernel, "FlushConsoleInputBuffer", wt.BOOL, wt.HANDLE)
        self.wait = _api(kernel, "WaitForSingleObject", wt.DWORD, wt.HANDLE, wt.DWORD)
        self.read = _api(kernel, "ReadConsoleInputW", wt.BOOL, wt.HANDLE,
                         ct.POINTER(_Record), wt.DWORD, ct.POINTER(wt.DWORD))

    def check_focus(self):
        if not self.window or self.foreground() != self.window:
            raise ConsoleError("Окно консоли не активно или терминал использует псевдоконсоль. " + TERMINAL_HINT)

    def prepare_attempt(self):
        self.check_focus()
        if not self.flush(self.handle):
            raise ct.WinError(ct.get_last_error())

    @contextmanager
    def capture(self):
        original = wt.DWORD()
        if not self.get_mode(self.handle, ct.byref(original)):
            raise ConsoleError(TERMINAL_HINT)
        # Disable processed/line/echo input, quick edit and VT input.
        mode = (original.value | 0x80) & ~(0x01 | 0x02 | 0x04 | 0x40 | 0x200)
        if not self.set_mode(self.handle, mode):
            raise ct.WinError(ct.get_last_error())
        try:
            self.prepare_attempt()
            yield
        finally:
            self.flush(self.handle)
            if not self.set_mode(self.handle, original.value):
                raise ct.WinError(ct.get_last_error())

    def next_key(self, deadline=None):
        """Return one key, stamping at read time. Deadlines are absolute ns."""
        record, count = _Record(), wt.DWORD()
        while True:
            self.check_focus()
            timeout_ms = 100
            if deadline is not None:
                remaining = deadline - perf_counter_ns()
                if remaining <= 0:
                    raise ConsoleError("Истекло время ожидания отпускания клавиши. " + TERMINAL_HINT)
                timeout_ms = min(timeout_ms, (remaining + 999_999) // 1_000_000)
            status = self.wait(self.handle, timeout_ms)
            if status == 258:  # WAIT_TIMEOUT
                continue
            if status != 0 or not self.read(self.handle, ct.byref(record), 1, ct.byref(count)):
                raise ct.WinError(ct.get_last_error())
            ns = perf_counter_ns()
            self.check_focus()
            if record.kind == 0x10 and not record.event.focus:
                raise ConsoleError("Сеанс прерван при потере фокуса.")
            if record.kind != 1:
                continue
            k = record.event.key
            if k.down and (k.vk == ESC or (k.vk == ord("C") and k.flags & 0x0C)):
                raise KeyboardInterrupt
            # Retain only candidate task characters, never arbitrary text.
            char = k.char if k.down and k.char in PHRASE else ""
            return Key(k.vk, bool(k.down), ns, char, k.repeat, k.flags)


def verify_releases(read_key):
    print("Проверка терминала: удерживайте точку примерно полсекунды и отпустите.", flush=True)
    while True:
        key = read_key()
        if key.down and key.vk not in MODIFIERS:
            break
    if key.char != "." or key.repeat != 1 or key.vk in (0, 0xE7) or key.flags & CTRL_ALT:
        raise ConsoleError("Для проверки требуется одно нажатие точки.")
    deadline = key.ns + 4_000_000_000
    while True:
        release = read_key(deadline)
        if release.vk in MODIFIERS:
            continue
        if release.vk != key.vk:
            raise ConsoleError("Проверка прервана другой клавишей.")
        if not release.down:
            if release.ns - key.ns < 200_000_000:
                raise ConsoleError("Слишком короткое удержание или терминал передаёт события парой. " + TERMINAL_HINT)
            return
