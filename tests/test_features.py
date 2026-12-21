import pytest

from src.features import FEATURE_COLUMNS, measure, validate_seconds


def strokes():
    # 100 ms between presses, 150 ms held: all UD are negative.
    return [(i * 100_000_000, i * 100_000_000 + 150_000_000) for i in range(11)]


def test_known_intervals_and_rate():
    result = measure(strokes())
    assert result.seconds == pytest.approx((.15, .10, -.05) * 10 + (.15,))
    assert result.duration == pytest.approx(1.15)
    assert result.keys_per_second == pytest.approx(11 / 1.15)


def test_last_release_can_follow_enter_release():
    pairs = strokes()
    pairs[-2] = (900_000_000, 1_300_000_000)
    result = measure(pairs)
    assert result.duration == pytest.approx(1.3)
    assert result.seconds[-4:] == pytest.approx((.4, .1, -.3, .15))


def test_positive_and_zero_flight():
    pairs = strokes()
    pairs[0] = (0, 40_000_000)
    pairs[1] = (100_000_000, 200_000_000)
    assert measure(pairs).seconds[:6] == pytest.approx((.04, .1, .06, .1, .1, 0))


@pytest.mark.parametrize("pairs", [[], strokes()[:-1], [(2, 1)] * 11,
                                    [(1, 1)] * 11, list(reversed(strokes()))])
def test_invalid_timestamps(pairs):
    with pytest.raises(ValueError):
        measure(pairs)


@pytest.mark.parametrize("value", [.123, float("nan"), float("inf")])
def test_invalid_identity_or_nonfinite(value):
    values = list(measure(strokes()).seconds)
    values[FEATURE_COLUMNS.index("UD.period.t")] = value
    with pytest.raises(ValueError):
        validate_seconds(values)
