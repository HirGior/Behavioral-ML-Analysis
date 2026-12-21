import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.cmu_eda import CSV_PATH, IDS, read_table
from src.preprocessing import (FEATURE_SETS, audit_cmu, model_pipeline, prepare_cmu,
                               prepare_volunteers, xy)
from src.storage import COLUMNS


@pytest.fixture(scope="module")
def cmu():
    if not CSV_PATH.is_file():
        pytest.skip("Требуется исходный CSV CMU.")
    return prepare_cmu()[0]


def test_cmu_sessions_keys_and_subject_counts(cmu):
    seen_keys, seen_sessions = set(), set()
    subjects = set(cmu["train"].subject)
    assert len(subjects) == 51
    for split, expected in (("train", {1, 2, 3, 4, 5}), ("validation", {6}), ("test", {7, 8})):
        rows = cmu[split]
        sessions = set(rows.sessionIndex)
        keys = set(rows[IDS].itertuples(index=False, name=None))
        assert sessions == expected and seen_sessions.isdisjoint(sessions)
        assert len(keys) == len(rows) and seen_keys.isdisjoint(keys)
        assert set(rows.subject) == subjects
        assert rows.groupby("subject").size().eq(50 * len(expected)).all()
        seen_sessions.update(sessions)
        seen_keys.update(keys)
    assert len(seen_keys) == 20400


@pytest.mark.parametrize(("variant", "prefixes", "width"), [
    ("Full", ("H.", "DD.", "UD."), 31), ("Reduced", ("H.", "UD."), 21),
])
def test_xy_matches_original_csv_for_every_split(cmu, variant, prefixes, width):
    original = read_table(CSV_PATH)
    columns = [c for c in original if c.startswith(prefixes)]
    negative_ud = 0
    for split, height in (("train", 12750), ("validation", 2550), ("test", 5100)):
        X, y = xy(cmu[split], variant)
        assert X.shape == (height, width)
        assert X.columns.tolist() == columns
        pd.testing.assert_frame_equal(X, original.loc[X.index, columns])
        pd.testing.assert_series_equal(y, original.loc[X.index, "subject"])
        negative_ud += int(X.filter(like="UD.").lt(0).sum().sum())
    assert negative_ud == 22118


def test_audit_rejects_misplaced_records(cmu):
    source = pd.concat(cmu.values()).sort_index()
    contaminated = dict(cmu)
    contaminated["train"] = pd.concat([cmu["train"], cmu["test"].iloc[:1]])
    with pytest.raises(ValueError, match="сеансов"):
        audit_cmu(source, contaminated)


@pytest.mark.parametrize("classifier", [LogisticRegression(), KNeighborsClassifier(), SVC()])
def test_scaler_in_pipeline_uses_only_train(cmu, classifier):
    pipeline = model_pipeline(classifier)
    scaler = pipeline.named_steps["scale"]
    assert isinstance(scaler, StandardScaler) and not hasattr(scaler, "mean_")
    preprocessing = pipeline[:-1]
    train, _ = xy(cmu["train"], "Reduced")
    preprocessing.fit(train)
    for name in ("validation", "test"):
        X, _ = xy(cmu[name], "Reduced")
        transformed = preprocessing.transform(X)
        np.testing.assert_allclose(transformed, (X - train.mean()) / train.std(ddof=0), atol=1e-12)
    assert scaler.n_samples_seen_ == 12750
    np.testing.assert_allclose(scaler.mean_, train.mean())
    assert not hasattr(classifier, "classes_")


def test_random_forest_pipeline_passes_raw_values():
    forest = RandomForestClassifier()
    assert model_pipeline(forest).steps == [("scale", "passthrough"), ("classifier", forest)]


def test_empty_volunteer_directory_and_header_only(tmp_path):
    for with_header in (False, True):
        if with_header:
            pd.DataFrame(columns=COLUMNS).to_csv(tmp_path / "v001-001.csv", index=False)
        rows = prepare_volunteers(tmp_path)
        for variant, columns in FEATURE_SETS.items():
            X, y = xy(rows, variant)
            assert X.shape == (0, len(columns)) and y.empty


def test_partial_local_session_and_duplicate_detection(tmp_path, cmu):
    partial = cmu["train"].iloc[:3].assign(subject="v001")
    partial.to_csv(tmp_path / "v001-001.csv", index=False)
    X, y = xy(prepare_volunteers(tmp_path), "Full")
    assert X.shape == (3, 31) and y.tolist() == ["v001"] * 3
    partial.to_csv(tmp_path / "copy.csv", index=False)
    with pytest.raises(ValueError, match="повтор"):
        prepare_volunteers(tmp_path)


def test_cmu_rows_rejected_by_local_loader(tmp_path, cmu):
    cmu["train"].iloc[:1].to_csv(tmp_path / "misplaced.csv", index=False)
    with pytest.raises(ValueError, match="участников"):
        prepare_volunteers(tmp_path)
