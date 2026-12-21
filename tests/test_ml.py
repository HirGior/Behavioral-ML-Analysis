import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src import ml
from src.cmu_eda import CSV_PATH, read_table, verify
from src.preprocessing import FEATURE_SETS, xy


@pytest.fixture(scope="module")
def sessions():
    if not CSV_PATH.is_file():
        pytest.skip("Требуется исходный CSV CMU.")
    data = read_table(CSV_PATH)
    # Keep unit tests small; exercise all three roles on development sessions only.
    sample = data[data.subject.isin(data.subject.unique()[:3]) & (data.rep <= 12)]
    return [sample.loc[sample.sessionIndex == i] for i in (1, 2, 3)]


@pytest.mark.parametrize(("name", "params"), [
    ("LogisticRegression", {"C": 1}),
    ("KNN", {"n_neighbors": 3, "weights": "distance"}),
    ("SVC", {"C": 10, "gamma": "scale"}),
    ("RandomForest", {"n_estimators": 8, "max_depth": 15}),
    ("Dummy", {"strategy": "most_frequent"}),
])
def test_training_reproduces_predictions(sessions, name, params):
    train, validation, _ = sessions
    X, y = xy(train, "Reduced")
    X_val, _ = xy(validation, "Reduced")
    with threadpool_limits(limits=1):
        first = ml.build(name, params).fit(X, y)
        other = ml.build(name, params).fit(X, y)
        np.testing.assert_array_equal(first.predict(X_val), other.predict(X_val))
    assert first.classes_.tolist() == sorted(y.unique())
    if name in {"LogisticRegression", "KNN", "SVC"}:
        assert isinstance(first.named_steps["scale"], StandardScaler)
        np.testing.assert_allclose(first.named_steps["scale"].mean_, X.mean())


def test_tuning_data_boundary_and_selection(sessions, monkeypatch):
    train, validation, _ = sessions
    observed = []
    original = ml.timed_fit
    def checked_fit(pipe, X, y):
        assert X.index.equals(train.index) and y.equals(train.subject)
        assert set(X.columns).isdisjoint(ml.IDS)
        observed.append(len(X))
        return original(pipe, X, y)
    monkeypatch.setattr(ml, "timed_fit", checked_fit)
    monkeypatch.setattr(ml, "GRIDS", {"LogisticRegression": {"C": [.1, 1]}})
    real_score = ml.f1_score
    def checked_score(y, predicted, **kwargs):
        assert y.equals(validation.subject)
        return real_score(y, predicted, **kwargs)
    monkeypatch.setattr(ml, "f1_score", checked_score)
    trials = ml.tune(train, validation)
    assert len(trials) == len(observed) == 5
    chosen = ml.choose(trials)
    winner = chosen.loc[chosen.validation_winner].iloc[0]
    assert winner.validation_f1_macro == trials.loc[trials.model != "Dummy", "validation_f1_macro"].max()
    for row in chosen.itertuples():
        candidates = trials[(trials.model == row.model) & (trials.features == row.features)]
        assert row.parameters == candidates.loc[candidates.validation_f1_macro.idxmax(), "parameters"]


def test_metrics_on_known_outcomes():
    scores, report, matrix = ml.score_test(["a", "a", "b", "b"], ["a", "a", "a", "b"], ["a", "b"])
    assert scores == pytest.approx({"accuracy": .75, "precision_macro": 5/6,
                                    "recall_macro": .75, "f1_macro": (4/5 + 2/3)/2,
                                    "correct": 3, "incorrect": 1})
    np.testing.assert_array_equal(matrix, [[2, 0], [1, 1]])
    assert report["a"]["support"] == report["b"]["support"] == 2


def test_final_refit_and_bundle_roundtrip(tmp_path, sessions):
    train, validation, holdout = sessions
    dev = pd.concat([train, validation])
    chosen = pd.DataFrame([{"model": "LogisticRegression", "features": "Full",
                            "parameters": '{"C":1}', "validation_f1_macro": .5}])
    audit = {"md5": verify(CSV_PATH.read_bytes())}
    out = tmp_path / "results"
    metrics = ml.evaluate(chosen, dev, holdout, audit, out, tmp_path / "models")
    bundle = joblib.load(tmp_path / "models/LogisticRegression_Full.joblib")
    meta = bundle["metadata"]
    assert meta["feature_names"] == list(FEATURE_SETS["Full"])
    assert meta["refit_sessions"] == [1, 2] and meta["refit_rows"] == len(dev)
    X_dev, _ = xy(dev, "Full")
    scaler = bundle["pipeline"].named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, X_dev.mean())
    assert scaler.n_samples_seen_ == len(dev)
    recorded = pd.read_csv(out / "predictions.csv")
    assert recorded[ml.IDS].equals(holdout[ml.IDS].reset_index(drop=True))
    np.testing.assert_array_equal(bundle["pipeline"].predict(xy(holdout, "Full")[0]), recorded.predicted_subject)
    assert metrics.reload_match.all()
    report = json.loads((out / "classification_reports/LogisticRegression_Full.json").read_text())
    assert report["macro avg"]["f1-score"] == pytest.approx(metrics.iloc[0].f1_macro)
