import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import comparison as c
from src import comparison_plots as plots


def test_pairs_count_both_directions_once():
    matrix = pd.DataFrame([[30, 2, 0], [1, 21, 6], [0, 0, 15]],
                          index=list("abc"), columns=list("abc"))
    pairs = c.confused_pairs(matrix)
    assert pairs.values.tolist() == [["b", "c", 6, 0, 6], ["a", "b", 2, 1, 3]]
    assert pairs.total.sum() == matrix.to_numpy().sum() - np.trace(matrix)


def test_session_uses_separate_denominators():
    pred = pd.DataFrame({"model": "KNN", "features": "Full", "sessionIndex": [7, 7, 8, 8, 8, 8],
                         "subject": ["a"]*6, "predicted_subject": list("abaaab")})
    row = c.session_table(pred).iloc[0]
    assert (row.accuracy_7, row.accuracy_8, row.delta_8_minus_7_pp) == (.5, .75, 25.)


def test_reduction_is_signed_absolute_percentage_points():
    rows = pd.DataFrame({"model": "KNN", "features": ["Reduced", "Full"],
                         "accuracy": [.8, .9], "f1_macro": [.71, .76], "validation_f1_macro": [.9, .88]})
    result = c.reduction_table(rows).iloc[0]
    np.testing.assert_allclose(result.iloc[1:].astype(float), [-10, -5, 2])


@pytest.fixture(scope="module")
def saved():
    if not (c.ML / "metrics.csv").is_file() or not (c.ROOT / "models/RandomForest_Full.joblib").is_file():
        pytest.skip("Требуются сохранённые результаты этапов 5–6.")
    return c.collect()


def test_winner_error_counts_and_subject_rankings(saved):
    t, checks = saved
    assert checks["predictions_checked"] == 45900
    winner = t["models"].loc[t["models"].validation_winner].iloc[0]
    assert winner.incorrect == t["confused_pairs"].total.sum()
    assert winner.correct == t["participants"].correct.sum()
    assert winner.f1_macro == pytest.approx(t["participants"].f1.mean())
    assert t["participants"].f1.is_monotonic_increasing
    assert t["participants"].support.eq(100).all()


def test_all_eight_figures_match_table_values(saved, tmp_path, monkeypatch):
    tables, _ = saved
    source = tables["models"].set_index(["model", "features"])
    fields = {"accuracy": ("accuracy", 100), "macro_f1": ("f1_macro", 100),
              "fit_time": ("fit_s", 1), "prediction_time": ("predict_s", 1000)}
    seen = []

    def check(fig, directory, name):
        ax = fig.axes[0]
        if name in fields:
            field, factor = fields[name]
            for series, variant in zip(ax.collections, ("Full", "Reduced"), strict=True):
                expected = source.xs(variant, level="features").loc[c.MODELS, field]
                np.testing.assert_allclose(series.get_offsets()[:, 0], expected * factor)
        elif name == "validation_test":
            keys = [(m, f) for m in c.MODELS for f in ("Full", "Reduced")]
            for series, field in zip(ax.collections, ["validation_f1_macro", "f1_macro"], strict=True):
                np.testing.assert_allclose(series.get_offsets()[:, 0], source.loc[keys, field]*100)
        elif name == "confusion":
            np.testing.assert_array_equal(ax.images[0].get_array(), tables["confusion"])
        elif name == "participant_f1":
            scores = np.concatenate([a.collections[0].get_offsets()[:, 0] for a in fig.axes])
            labels = [tick.get_text() for a in fig.axes for tick in a.get_yticklabels()]
            np.testing.assert_allclose(scores, tables["participants"].f1*100)
            assert labels == tables["participants"].subject.tolist()
        elif name == "feature_importance":
            widths = [p.get_width() for a in fig.axes for p in a.patches]
            labels = [tick.get_text() for a in fig.axes for tick in a.get_yticklabels()]
            np.testing.assert_allclose(widths, tables["importance"].importance*100)
            assert labels == tables["importance"].feature.tolist()
        seen.append(name)
        plt.close(fig)

    monkeypatch.setattr(plots, "save", check)
    plots.draw(tables, tmp_path)
    assert set(seen) == set(fields) | {"validation_test", "confusion", "participant_f1", "feature_importance"}
