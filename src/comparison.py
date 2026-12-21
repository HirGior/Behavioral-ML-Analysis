"""Compare saved CMU predictions and read the fitted forest's importances."""

import json
from itertools import combinations

import joblib
import numpy as np
import pandas as pd

from .cmu_eda import IDS, ROOT
from .features import FEATURE_COLUMNS
from .ml import score_test, write_json

ML = ROOT / "results/ml"
OUT = ROOT / "results/comparison"
CONFIG = ["model", "features"]
MODELS = ["LogisticRegression", "KNN", "SVC", "RandomForest"]


def reduction_table(metrics):
    """Signed change in percentage points when removing DD."""
    data = metrics[metrics.model != "Dummy"].set_index(CONFIG)
    full, reduced = (data.xs(name, level="features") for name in ("Full", "Reduced"))
    columns = ["accuracy", "f1_macro", "validation_f1_macro"]
    return ((reduced[columns] - full[columns]) * 100).add_suffix("_delta_pp").reset_index()


def session_table(pred):
    counts = pred.assign(hit=pred.subject.eq(pred.predicted_subject)).groupby(CONFIG + ["sessionIndex"])
    table = counts.hit.agg(["sum", "size"]).unstack("sessionIndex")
    result = pd.DataFrame(index=table.index)
    for session in (7, 8):
        result[f"correct_{session}"] = table["sum", session]
        result[f"attempts_{session}"] = table["size", session]
        result[f"accuracy_{session}"] = table["sum", session] / table["size", session]
    result["delta_8_minus_7_pp"] = 100 * (result.accuracy_8 - result.accuracy_7)
    return result.reset_index()


def confused_pairs(matrix):
    rows = []
    for a, b in combinations(matrix.index, 2):
        forward, backward = int(matrix.at[a, b]), int(matrix.at[b, a])
        if forward + backward:
            rows.append((a, b, forward, backward, forward + backward))
    pairs = pd.DataFrame(rows, columns=["a", "b", "a_to_b", "b_to_a", "total"])
    return pairs.sort_values(["total", "a", "b"], ascending=[False, True, True], ignore_index=True)


def collect():
    metrics = pd.read_csv(ML / "metrics.csv")
    params = pd.read_csv(ML / "hyperparameters.csv")
    pred = pd.read_csv(ML / "predictions.csv")
    saved = json.loads((ML / "summary.json").read_text(encoding="utf-8"))
    eda = json.loads((ROOT / "results/eda/summary.json").read_text(encoding="utf-8"))
    winner = saved["validation_winner"]
    if (winner["model"], winner["features"]) != ("RandomForest", "Full"):
        raise ValueError("Победитель исходного эксперимента изменился.")
    metrics = metrics.merge(params, on=CONFIG, validate="one_to_one", suffixes=("", "_selected"))
    np.testing.assert_allclose(metrics.validation_f1_macro, metrics.validation_f1_macro_selected, atol=1e-12, rtol=0)
    expected = {(m, f) for m in MODELS for f in ("Full", "Reduced")} | {("Dummy", "Full")}
    if set(metrics[CONFIG].itertuples(index=False, name=None)) != expected or set(pred.groupby(CONFIG).groups) != expected:
        raise ValueError("Неполный комплект конфигураций.")
    if pred.duplicated(CONFIG + IDS).any():
        raise ValueError("Повторные идентификаторы попыток.")
    classes = sorted(pred.subject.unique())
    verified = []
    for r in metrics.itertuples():
        block = pred[(pred.model == r.model) & (pred.features == r.features)]
        counts = block.groupby(["subject", "sessionIndex"]).rep.count()
        if (len(classes) != 51 or len(counts) != 102 or not counts.eq(50).all()
                or set(block.sessionIndex) != {7, 8} or not block.rep.between(1, 50).all()
                or not block.predicted_subject.isin(classes).all()):
            raise ValueError("Неверный состав тестовых попыток.")
        scores, report, cm = score_test(block.subject, block.predicted_subject, classes)
        np.testing.assert_allclose(list(scores.values()), [getattr(r, k) for k in scores], atol=1e-12, rtol=0)
        tag = f"{r.model}_{r.features}"
        original_cm = pd.read_csv(ML / "confusion_matrices" / f"{tag}.csv", index_col=0)
        pd.testing.assert_frame_equal(cm, original_cm)
        verified.append(tag)
        if tag == "RandomForest_Full":
            matrix = cm
            participants = pd.DataFrame([report[s] for s in classes], index=pd.Index(classes, name="subject"))
            stored = json.loads((ML / "classification_reports" / f"{tag}.json").read_text())
            np.testing.assert_allclose(participants, [[stored[s][k] for k in participants] for s in classes],
                                       atol=1e-12, rtol=0)
            participants["correct"] = np.diag(cm)
            participants["support"] = participants.support.astype(int)
            participants = participants.rename(columns={"f1-score": "f1"}).sort_values(["f1", "subject"]).reset_index()

    bundle = joblib.load(ROOT / "models/RandomForest_Full.joblib")
    names = bundle["metadata"]["feature_names"]
    forest = bundle["pipeline"].named_steps["classifier"]
    if (tuple(names) != FEATURE_COLUMNS or list(forest.feature_names_in_) != names
            or bundle["metadata"]["md5"] != eda["md5"] or bundle["metadata"]["dataset"] != "CMU"):
        raise ValueError("Метаданные леса не согласуются с набором признаков CMU.")
    importance = pd.DataFrame({"feature": names, "importance": forest.feature_importances_})
    np.testing.assert_allclose(importance.importance.sum(), 1, atol=1e-12, rtol=0)
    importance = importance.sort_values("importance", ascending=False, ignore_index=True)
    metrics = metrics.drop(columns=["validation_f1_macro_selected", "train_fit_s"])
    metrics["test_minus_validation_f1_pp"] = 100 * (metrics.f1_macro - metrics.validation_f1_macro)
    tables = {"models": metrics, "reduction": reduction_table(metrics), "sessions": session_table(pred),
              "participants": participants, "confusion": matrix, "confused_pairs": confused_pairs(matrix),
              "importance": importance}
    checks = {"verified_configurations": verified, "predictions_checked": len(pred),
              "participants_checked": len(classes), "feature_importances_checked": len(names)}
    return tables, checks


def main():
    from .comparison_plots import draw
    from .comparison_report import make_report

    tables, checks = collect()
    directory = OUT / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=name == "confusion")
    draw(tables, OUT / "graphs")
    summary, report = make_report(tables, checks)
    write_json(OUT / "summary.json", summary)
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print(OUT / "report.md")


if __name__ == "__main__":
    main()
