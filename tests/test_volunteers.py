import json

import joblib
import pandas as pd
import pytest

from src import volunteers as v
from src.cmu_eda import CSV_PATH, read_table
from src.storage import COLUMNS


@pytest.fixture(scope="module")
def fixture_rows():
    # Real public measurements used exclusively as integration fixtures in tmp_path.
    if not CSV_PATH.is_file():
        pytest.skip("Требуется исходный CSV CMU для интеграционной фикстуры.")
    source = read_table(CSV_PATH)
    sample = source[source.subject.isin(source.subject.unique()[:2]) &
                    source.sessionIndex.le(4) & source.rep.le(20)].copy()
    sample.subject = sample.subject.map(dict(zip(sample.subject.unique(), ["v001", "v002"])))
    return sample


def test_empty_collection_and_reserved_session(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    out, models = tmp_path / "results", tmp_path / "models"
    empty = v.run(source, out, models)
    assert empty["subjects"] == empty["rows_read"] == 0
    assert empty["status"] == "insufficient_data"
    pd.DataFrame(columns=COLUMNS).to_csv(source / "v001-001.csv", index=False)
    reserved = v.run(source, out, models)
    assert reserved["sessions"][0]["attempts"] == 0
    assert reserved["missing_or_incomplete_sessions"]["v001"] == [1, 2, 3]
    assert not models.exists() and not list(out.rglob("metrics.csv"))


def test_two_subjects_but_incomplete_required_session(tmp_path, fixture_rows):
    sample = fixture_rows.loc[~((fixture_rows.subject == "v002") &
                                (fixture_rows.sessionIndex == 2) & (fixture_rows.rep == 7))]
    sample.to_csv(tmp_path / "fixture.csv", index=False)
    audit = v.run(tmp_path, tmp_path / "results", tmp_path / "models")
    assert audit["status"] == "insufficient_data"
    assert audit["eligible_subjects"] == ["v001"]
    assert audit["missing_or_incomplete_sessions"]["v002"] == [2]
    assert not (tmp_path / "models").exists()


def test_duplicates_omissions_and_bad_timings(tmp_path, fixture_rows):
    frame = fixture_rows.iloc[:20].copy()
    frame.iloc[0, frame.columns.get_loc("H.period")] = -1
    frame.iloc[1, frame.columns.get_loc("DD.period.t")] += 1
    frame.iloc[2, frame.columns.get_loc("UD.period.t")] = float("nan")
    pd.concat([frame, frame.iloc[[-1]]]).to_csv(tmp_path / "part.csv", index=False)
    _, audit = v.audit_files(tmp_path)
    assert audit["missing_values"] == audit["duplicate_rows"] == audit["duplicate_attempt_ids"] == 1
    assert audit["invalid_timing_rows"] == 3 and not audit["sessions"][0]["complete"]
    assert audit["rows_read"] == 21


def test_wrong_header_blocks_experiment(tmp_path):
    pd.DataFrame(columns=COLUMNS[:-1]).to_csv(tmp_path / "bad.csv", index=False)
    result = v.run(tmp_path, tmp_path / "out", tmp_path / "models")
    assert not result["schema_compatible"] and "bad.csv" in result["file_errors"]
    assert result["status"] == "invalid_data" and not (tmp_path / "models").exists()


def test_complete_experiment_uses_only_eligible_local_sessions(tmp_path, fixture_rows):
    from src.research_view import demo_data, recognize
    data, out, models = (tmp_path / name / "volunteers" for name in ("data", "results", "models"))
    data.mkdir(parents=True)
    extra = fixture_rows.iloc[:5].assign(subject="v003")
    pd.concat([fixture_rows, extra]).to_csv(data / "fixture.csv", index=False)
    result = v.run(data, out, models)
    assert result["status"] == "completed" and result["eligible_subjects"] == ["v001", "v002"]
    assert result["negative_ud"] > 0 and result["invalid_timing_rows"] == 0
    assert result["train_rows"] == 80 and result["test_rows"] == 40
    dest = out / result["run"]
    predicted = pd.read_csv(dest / "predictions.csv")
    assert len(predicted) == 9 * 40 and set(predicted.sessionIndex) == {3}
    assert set(predicted.subject) == {"v001", "v002"}
    metrics = pd.read_csv(dest / "metrics.csv")
    assert len(metrics) == 9 and metrics.reload_match.all()
    assert (metrics.correct + metrics.incorrect).eq(40).all()
    assert "validation_f1_macro" not in metrics
    selected = v.fixed_parameters(v.PARAMETERS)
    for row in selected.itertuples():
        tag = f"{row.model}_{row.features}"
        bundle = joblib.load(models / result["run"] / f"{tag}.joblib")
        meta = bundle["metadata"]
        assert meta["dataset"] == "volunteers" and "md5" not in meta
        assert meta["refit_sessions"] == [1, 2] and meta["classes"] == ["v001", "v002"]
        assert meta["parameters"] == json.loads(row.parameters)
        assert meta["feature_names"] == list(v.FEATURE_SETS[row.features])
        matrix = pd.read_csv(dest / "confusion_matrices" / f"{tag}.csv", index_col=0)
        assert matrix.shape == (2, 2) and matrix.sum(axis=1).tolist() == [20, 20]
        if row.model in {"KNN", "SVC", "LogisticRegression"}:
            assert bundle["pipeline"].named_steps["scale"].n_samples_seen_ == 80
    bundle, demo_rows = demo_data("volunteers", tmp_path)
    assert bundle["metadata"]["dataset"] == "volunteers"
    assert set(demo_rows.sessionIndex) == {3} and set(demo_rows.subject) == {"v001", "v002"}
    actual, predicted_subject, _ = recognize(bundle, demo_rows, 0)
    saved = predicted[(predicted.model == "RandomForest") & (predicted.features == "Full")].iloc[0]
    assert (actual, predicted_subject) == (saved.subject, saved.predicted_subject)
