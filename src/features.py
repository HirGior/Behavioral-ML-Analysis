"""CMU-compatible timing columns for the public fixed phrase."""

from dataclasses import dataclass
from math import isclose, isfinite

PHRASE = ".tie5Roanl"
KEY_NAMES = ("period", "t", "i", "e", "five", "Shift.r", "o", "a", "n", "l", "Return")


def _column_names():
    for i, name in enumerate(KEY_NAMES):
        yield f"H.{name}"
        if i + 1 < len(KEY_NAMES):
            pair = f"{name}.{KEY_NAMES[i + 1]}"
            yield f"DD.{pair}"
            yield f"UD.{pair}"


FEATURE_COLUMNS = tuple(_column_names())


@dataclass(frozen=True)
class Measurement:
    seconds: tuple[float, ...]
    duration: float
    keys_per_second: float


def validate_seconds(values):
    if len(values) != len(FEATURE_COLUMNS) or not all(map(isfinite, values)):
        raise ValueError("Неполный набор временных признаков.")
    for i in range(0, len(values), 3):
        if values[i] <= 0:
            raise ValueError("Удержание должно иметь положительную длительность.")
        if i + 1 < len(values):
            hold, dd, ud = values[i:i + 3]
            if dd < 0 or not isclose(dd, hold + ud, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Нарушена согласованность H, DD и UD.")


def measure(strokes: list[tuple[int, int]]) -> Measurement:
    """Pairs (down_ns, up_ns) ordered by down, including the final Enter."""
    if len(strokes) != len(KEY_NAMES):
        raise ValueError("Требуются все клавиши строки и Enter.")
    intervals = []
    for i, (down, up) in enumerate(strokes):
        intervals.append(up - down)
        if i + 1 < len(strokes):
            next_down = strokes[i + 1][0]
            intervals.extend((next_down - down, next_down - up))
    seconds = tuple(value / 1_000_000_000 for value in intervals)
    validate_seconds(seconds)
    duration = (max(up for _, up in strokes) - strokes[0][0]) / 1_000_000_000
    return Measurement(seconds, duration, len(strokes) / duration)
