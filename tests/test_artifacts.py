import json

import pandas as pd
import pytest
from PIL import Image

from src import artifacts as a
from src.cmu_eda import CSV_PATH


def timing_rows(sessions):
    rows = []
    for session in sessions:
        rows.append({"subject": "s001", "sessionIndex": session, "rep": 1,
                     **dict.fromkeys(a.H, .1), **dict.fromkeys(a.DD, .05),
                     **dict.fromkeys(a.UD, -.05)})
    return pd.DataFrame(rows)


def test_p99_is_positional_and_rejects_holdout_sessions():
    rows = timing_rows(range(1, 9))
    rows[a.H[0]] = [0, 1, 2, 3, 4, 100, 200, 300]
    thresholds = a.train_thresholds(rows[rows.sessionIndex <= 5])
    assert list(thresholds.index) == a.H + a.DD
    assert thresholds[a.H[0]] == pytest.approx(3.96)
    assert thresholds[a.H[1]] == pytest.approx(.1)
    with pytest.raises(ValueError, match="1–5"):
        a.train_thresholds(rows)


def test_strict_exceedance_overlap_and_rounding_are_separate():
    rows = timing_rows(range(1, 6))
    thresholds = a.train_thresholds(rows)
    rows.loc[1, [a.H[0], a.DD[0]]] = [.2, .15]
    rows.loc[2, a.H[-1]] = .2
    rows.loc[3, a.UD[0]] += a.ROUNDING_TOLERANCE
    rows.loc[4, a.UD[0]] += .0002
    flags = a.mark(rows, thresholds)
    assert flags.flagged.tolist() == [False, True, True, False, False]
    assert flags.long_h.tolist() == [0, 1, 1, 0, 0]
    assert flags.long_dd.tolist() == [0, 1, 0, 0, 0]
    assert (flags.negative_ud == 10).all()
    assert flags.identity_violations.tolist() == [0, 0, 0, 0, 1]
    counts = a.distribution(flags, "subject").iloc[0]
    assert counts.with_both == 1 and counts.flagged == 2 and counts.flagged_pct == 40


def prediction_fixture():
    test = pd.DataFrame({"subject": ["a", "a", "b"], "sessionIndex": [7]*3,
                         "rep": [1, 2, 1], "flagged": [True, True, False]})
    predictions = test[a.IDS].assign(predicted_subject=["a", "b", "b"],
                                     model="RandomForest", features="Full")
    return test, predictions


def test_predictions_join_by_key_and_f1_has_explicit_denominators():
    test, predictions = prediction_fixture()
    mixed = pd.concat([predictions.iloc[::-1], predictions.assign(features="Reduced")])
    scores = a.group_scores(test, mixed).set_index("flagged")
    flagged = scores.loc[True]
    assert (flagged.attempts, flagged.subjects, flagged.correct) == (2, 1, 1)
    assert flagged.accuracy == .5
    assert flagged.macro_f1_all == pytest.approx(1/3)
    assert flagged.macro_f1_present == pytest.approx(2/3)
    assert scores.loc[False, "accuracy"] == 1


@pytest.mark.parametrize("problem", ["duplicate", "missing", "extra", "unknown_class"])
def test_inconsistent_prediction_file_is_rejected(problem):
    test, predictions = prediction_fixture()
    if problem == "duplicate":
        predictions = pd.concat([predictions, predictions.iloc[:1]])
    elif problem == "missing":
        predictions = predictions.iloc[1:]
    elif problem == "extra":
        predictions = pd.concat([predictions, predictions.iloc[:1].assign(rep=99)])
    else:
        predictions.loc[0, "predicted_subject"] = "unknown"
    with pytest.raises(ValueError):
        a.group_scores(test, predictions)


def test_real_artifact_outputs_match_sources(tmp_path, monkeypatch):
    metrics_path = a.ROOT / "results/ml/metrics.csv"
    if not all(p.is_file() for p in (CSV_PATH, metrics_path, a.ROOT / "results/ml/predictions.csv")):
        pytest.skip("Требуются локальные данные и сохранённые результаты CMU.")
    monkeypatch.setattr(a, "OUT", tmp_path)
    a.main()
    s = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    flags = pd.read_csv(tmp_path / "tables/attempts.csv")
    assert len(flags) == 20400 and not flags.duplicated(a.IDS).any()
    assert s["long_dd_intervals"] == flags.long_dd.sum() == 1579
    assert s["long_h_intervals"] == flags.long_h.sum() == 2817
    assert s["totals"]["negative_ud"] == 22118
    assert s["identity_checks"] == 204000 and s["totals"]["identity_violations"] == 0
    assert [r["flagged"] for r in s["splits"]] == [1785, 318, 702]
    for table in ("subjects", "sessions", "subject_sessions", "splits"):
        counts = pd.read_csv(tmp_path / f"tables/{table}.csv")
        assert counts.flagged.sum() == flags.flagged.sum()
        assert counts.attempts.sum() == len(flags)
    groups = pd.read_csv(tmp_path / "tables/test_groups.csv")
    original = pd.read_csv(metrics_path).query("model == 'RandomForest' and features == 'Full'").iloc[0]
    assert groups.correct.sum() == original.correct
    assert groups.correct.sum() / groups.attempts.sum() == pytest.approx(original.accuracy)
    assert groups.subjects.tolist() == [51, 44]
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    for name in ("sessions.png", "long_pauses.png", "test_accuracy.png"):
        assert f"graphs/{name}" in report
        with Image.open(tmp_path / "graphs" / name) as graph:
            assert graph.info["dpi"] == pytest.approx((300, 300), abs=.01)
            graph.verify()
