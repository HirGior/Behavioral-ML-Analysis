import json
import numpy as np
import pandas as pd
import pytest
from src import learning_curves as lc
from src.preprocessing import prepare_cmu
from src.ml import score_test
from src.cmu_eda import CSV_PATH


@pytest.mark.skipif(not CSV_PATH.is_file(), reason="Requires local CMU CSV")
def test_nested_balanced_reproducible_holdout():
    splits, _ = prepare_cmu()
    subjects = lc.select_subjects(splits["train"].subject)
    assert subjects == lc.select_subjects(splits["train"].subject.iloc[::-1])
    assert len(subjects) == len(set(subjects)) == 5
    dev = pd.concat([splits["train"], splits["validation"]])
    dev = dev[dev.subject.isin(subjects)]
    test = splits["test"].loc[splits["test"].subject.isin(subjects)]
    assert len(test) == 500 and test.groupby("subject").size().eq(100).all()
    original = test.copy(deep=True)
    orders = []
    for seed in lc.SEEDS:
        order = lc.nested_order(dev, seed)
        pd.testing.assert_frame_equal(order, lc.nested_order(dev, seed))
        orders.append(tuple(order["index"]))
        previous = set()
        for size in lc.SIZES:
            train = lc.subset(dev, order, size)
            assert len(train) == size * 5 and not train.duplicated(lc.IDS).any()
            assert train.groupby("subject").size().eq(size).all()
            assert previous.issubset(train.index)
            assert set(train.index).isdisjoint(test.index)
            assert set(train.sessionIndex) == set(range(1, 7))
            counts = train.groupby(["subject", "sessionIndex"]).size().unstack()
            assert (counts.max(axis=1)-counts.min(axis=1)).le(1).all()
            previous = set(train.index)
    assert len(set(orders)) == 5
    pd.testing.assert_frame_equal(original, test)


def test_saved_runs_metrics_predictions():
    runs = pd.read_csv(lc.OUT / "runs.csv")
    pred = pd.read_csv(lc.OUT / "predictions.csv")
    assert len(runs) == 104 and len(pred) == 52000
    fixed_keys = None
    for row in runs.itertuples():
        group = pred[(pred.model == row.model) & (pred.seed == row.seed) &
                     (pred.attempts_per_subject == row.attempts_per_subject)]
        keys = list(group[lc.IDS].itertuples(index=False, name=None))
        if fixed_keys is None:
            fixed_keys = keys
        assert keys == fixed_keys and len(set(keys)) == 500
        scores, _, _ = score_test(group.subject, group.predicted_subject, sorted(group.subject.unique()))
        for field, value in scores.items():
            assert getattr(row, field) == pytest.approx(value)
    summary = lc.aggregate(runs)
    stored = pd.read_csv(lc.OUT / "metrics.csv")
    pd.testing.assert_frame_equal(summary, stored)
    assert summary.loc[summary.attempts_per_subject.eq(300), "accuracy_std"].isna().all()
    assert summary.loc[summary.attempts_per_subject.lt(300), "accuracy_count"].eq(5).all()
    sample = runs.query("model == 'KNN' and attempts_per_subject == 10").accuracy
    assert summary.query("model == 'KNN' and attempts_per_subject == 10").accuracy_std.iloc[0] == pytest.approx(np.std(sample, ddof=1))
    data = json.loads((lc.OUT / "summary.json").read_text(encoding="utf-8"))
    assert data["runs"] == 104
    assert len(list((lc.OUT / "graphs").glob("*.png"))) == 3
