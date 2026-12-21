"""CMU model selection on a fixed validation session and final held-out evaluation."""

import json
import platform
import warnings
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .cmu_eda import IDS, ROOT
from .preprocessing import FEATURE_SETS, model_pipeline, prepare_cmu, xy

OUTPUT = ROOT / "results/ml"
MODELS = ROOT / "models"
SEED = 42
GRIDS = {
    "LogisticRegression": {"C": [0.1, 1, 10]},
    "KNN": {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"]},
    "SVC": {"C": [1, 10, 100], "gamma": ["scale", 0.01]},
    "RandomForest": {"n_estimators": [100, 200], "max_depth": [None, 15, 30]},
}


def build(name, params, *, tuning=False):
    if name == "Dummy":
        return Pipeline([("classifier", DummyClassifier(random_state=SEED, **params))])
    if name == "LogisticRegression":
        estimator = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=SEED, **params)
    elif name == "KNN":
        estimator = KNeighborsClassifier(n_jobs=1, **params)
    elif name == "SVC":
        estimator = SVC(kernel="rbf", cache_size=256, random_state=SEED, **params)
    elif name == "RandomForest":
        estimator = RandomForestClassifier(random_state=SEED, n_jobs=4 if tuning else 1, **params)
    else:
        raise ValueError(f"Unknown classifier: {name}")
    return model_pipeline(estimator)


def timed_fit(pipe, X, y):
    # A convergence failure stops the run, preserving the solver's diagnostic.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        start = perf_counter()
        pipe.fit(X, y)
        return perf_counter() - start


def tune(train, validation):
    trials = []
    for variant in FEATURE_SETS:
        X, y = xy(train, variant)
        X_val, y_val = xy(validation, variant)
        grids = dict(GRIDS)
        if variant == "Full":
            grids["Dummy"] = {"strategy": ["most_frequent"]}
        for name, grid in grids.items():
            for params in ParameterGrid(grid):
                pipe = build(name, params, tuning=True)
                seconds = timed_fit(pipe, X, y)
                predicted = pipe.predict(X_val)
                score = f1_score(y_val, predicted, average="macro", zero_division=0)
                trials.append({"model": name, "features": variant, "parameters": json.dumps(params),
                               "validation_f1_macro": score, "train_fit_s": seconds})
                del pipe
            print(f"Validation {name}/{variant} finished", flush=True)
    return pd.DataFrame(trials)


def choose(trials):
    # idxmax preserves the first candidate in iteration order on an exact tie.
    best = trials.groupby(["model", "features"], sort=False).validation_f1_macro.idxmax()
    selected = trials.loc[best].reset_index(drop=True).copy()
    main = selected[selected.model != "Dummy"]
    selected["validation_winner"] = selected.index == main.validation_f1_macro.idxmax()
    return selected


def select_and_save(train, validation, out):
    trials = tune(train, validation)
    selected = choose(trials)
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / "validation_results.csv", index=False)
    selected.to_csv(out / "hyperparameters.csv", index=False)
    return selected


def score_test(y, predictions, classes):
    report = classification_report(y, predictions, labels=classes, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y, predictions, labels=classes)
    macro = report["macro avg"]
    correct = int(matrix.trace())
    metrics = {"accuracy": correct / len(y), "precision_macro": macro["precision"],
               "recall_macro": macro["recall"], "f1_macro": macro["f1-score"],
               "correct": correct, "incorrect": len(y) - correct}
    return metrics, report, pd.DataFrame(matrix, index=pd.Index(classes, name="true_subject"),
                                         columns=classes)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def evaluate(selected, development, test, audit, out, models):
    models.mkdir(parents=True, exist_ok=True)
    reports = out / "classification_reports"
    matrices = out / "confusion_matrices"
    for folder in (reports, matrices):
        folder.mkdir(parents=True, exist_ok=True)
    results, predictions = [], []
    for row in selected.itertuples(index=False):
        tag = f"{row.model}_{row.features}"
        X, y = xy(development, row.features)
        X_test, y_test = xy(test, row.features)
        params = json.loads(row.parameters)
        pipe = build(row.model, params)
        fit_seconds = timed_fit(pipe, X, y)
        # Identical warm-up on development rows; time the first full test batch.
        pipe.predict(X.iloc[:32])
        start = perf_counter()
        predicted = pipe.predict(X_test)
        predict_seconds = perf_counter() - start

        scores, report, matrix = score_test(y_test, predicted, pipe.classes_)
        matrix.to_csv(matrices / f"{tag}.csv")
        write_json(reports / f"{tag}.json", report)
        records = test[IDS].copy()
        records["predicted_subject"] = predicted
        records["model"], records["features"] = row.model, row.features
        predictions.append(records)
        metadata = {"model": row.model, "feature_set": row.features, "feature_names": X.columns.tolist(),
                    "target": "subject", "units": "seconds", "classes": pipe.classes_.tolist(),
                    "dataset": audit.get("source", "CMU"), "random_state": SEED,
                    "refit_sessions": sorted(map(int, development.sessionIndex.unique())),
                    "refit_rows": len(X), "parameters": params, "sklearn_version": sklearn.__version__}
        if "md5" in audit:
            metadata["md5"] = audit["md5"]
        path = models / f"{tag}.joblib"
        joblib.dump({"pipeline": pipe, "metadata": metadata}, path, compress=3)
        del pipe
        restored = joblib.load(path)
        restored_pred = restored["pipeline"].predict(X_test.loc[:, restored["metadata"]["feature_names"]])
        if not np.array_equal(predicted, restored_pred):
            raise RuntimeError(f"Predictions changed after loading {tag}")
        del restored
        selection_score = ({"validation_f1_macro": row.validation_f1_macro}
                           if hasattr(row, "validation_f1_macro") else {})
        results.append({"model": row.model, "features": row.features, **selection_score, **scores,
                        "fit_s": fit_seconds, "predict_s": predict_seconds, "reload_match": True})
        print(f"Test {tag} finished", flush=True)
    metrics = pd.DataFrame(results)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    return metrics


def summarize(metrics, selected, audit):
    main = metrics.loc[metrics.model != "Dummy"]
    winner = selected.loc[selected.validation_winner].iloc[0]
    best = main[(main.model == winner.model) & (main.features == winner.features)].iloc[0]
    deltas = []
    for name, group in main.groupby("model", sort=False):
        diff = group.set_index("features").loc[:, ["validation_f1_macro", "f1_macro"]]
        delta = diff.loc["Reduced"] - diff.loc["Full"]
        deltas.append({"model": name, "validation_f1_delta": delta.validation_f1_macro,
                       "test_f1_delta": delta.f1_macro})
    return {"dataset": "CMU", "split_audit": audit, "seed": SEED, "selection_metric": "validation_f1_macro",
            "validation_candidates": sum(len(ParameterGrid(grid)) for grid in GRIDS.values()) * len(FEATURE_SETS),
            "baseline": "most_frequent", "validation_winner": best.to_dict(),
            "winner_parameters": json.loads(winner.parameters), "reduced_minus_full": deltas,
            "fastest_fit_main": main.loc[main.fit_s.idxmin(), ["model", "features", "fit_s"]].to_dict(),
            "fastest_predict_main": main.loc[main.predict_s.idxmin(), ["model", "features", "predict_s"]].to_dict(),
            "reload_matches": int(metrics.reload_match.sum()), "python": platform.python_version(),
            "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "joblib": joblib.__version__, "timing": "perf_counter; sequential, CPU, one thread at final fit and predict; "
            "one warm-up on first 32 development rows; one predict call for all 5100 test rows, including pipeline transforms"}


def write_report(metrics, selected, summary, out):
    table = metrics.merge(selected[["model", "features", "parameters"]], on=["model", "features"])
    best = summary["validation_winner"]
    lines = ["# Идентификация участников CMU по клавиатурному почерку", "",
             "В эксперименте 51 участник. Для каждой конфигурации параметры выбраны по macro-F1 на сеансе 6 "
             "(2 550 попыток) после обучения на сеансах 1–5 (12 750). Проверены 46 комбинаций и один "
             "базовый классификатор. При точном равенстве оценок выбирается первый вариант в порядке "
             "[таблицы валидации](validation_results.csv).", "",
             f"Победитель по validation — **{best['model']} / {best['features']}** с macro-F1 "
             f"**{best['validation_f1_macro']:.6f}**. На сеансах 7–8 его macro-F1 составил "
             f"**{best['f1_macro']:.6f}**, верных ответов — {best['correct']} из 5 100.", "",
             "Параметры и выбор победителя зафиксированы до итогового обучения на сеансах 1–6 "
             "(15 300 попыток). Все тестовые метрики каждой конфигурации получены из одного вектора "
             "предсказаний. Dummy предсказывает один наиболее частый тренировочный класс и использует Full.", "",
             "| Модель | Признаки | Параметры | F1 val | Accuracy test | Precision macro | Recall macro | F1 macro test | Верно | Ошибок | Fit, с | Predict, с |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in table.itertuples(index=False):
        lines.append(f"| {r.model} | {r.features} | `{r.parameters}` | {r.validation_f1_macro:.5f} | {r.accuracy:.5f} "
                     f"| {r.precision_macro:.5f} | {r.recall_macro:.5f} | {r.f1_macro:.5f} "
                     f"| {r.correct} | {r.incorrect} | {r.fit_s:.6f} | {r.predict_s:.6f} |")
    lines += ["", "## Влияние исключения DD", "",
              "Разность macro-F1 рассчитана как Reduced минус Full после подбора параметров отдельно для каждого набора.", "",
              "| Модель | Разность на validation | Разность на test |", "|---|---:|---:|"]
    for row in summary["reduced_minus_full"]:
        lines.append(f"| {row['model']} | {row['validation_f1_delta']:+.6f} | {row['test_f1_delta']:+.6f} |")
    fit, predict = summary["fastest_fit_main"], summary["fastest_predict_main"]
    lines += ["", "## Время и воспроизводимость", "",
              f"Среди основных конфигураций быстрее всего обучилась {fit['model']} / {fit['features']} "
              f"({fit['fit_s']:.6f} с). Быстрее всего предсказала {predict['model']} / {predict['features']} "
              f"({predict['predict_s']:.6f} с). Время зависит от нагрузки компьютера.", "",
              "Время измерено perf_counter на CPU. Fit включает весь финальный Pipeline. После прогрева "
              "на одних и тех же 32 строках из train + validation измерен один вызов predict на всех "
              "5 100 тестовых строках, включая масштабирование. Подготовка таблиц, чтение с диска и расчёт "
              "метрик вынесены за границы таймера. Итоговые модели запускались последовательно в один поток. "
              "При подборе лес использовал до четырёх потоков. Seed — 42 для моделей с random_state.", "",
              "Для всех девяти файлов joblib полные векторы предсказаний до и после загрузки совпали. "
              "Макрометрики усредняются по 51 участнику, неопределённые значения precision или recall приняты равными нулю.", "",
              "[Предсказания по попыткам](predictions.csv) · [Отчёты по участникам](classification_reports/) · "
              "[Матрицы ошибок: строки — истинный участник, столбцы — предсказанный](confusion_matrices/) · "
              "[Параметры](hyperparameters.csv) · [Машиночитаемая сводка](summary.json)", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    print(f"Validation winner: {best['model']} / {best['features']}; "
          f"validation F1 = {best['validation_f1_macro']:.6f}, test F1 = {best['f1_macro']:.6f}")
    print(f"Fastest main models: fit {fit['model']} / {fit['features']} ({fit['fit_s']:.6f} s), "
          f"predict {predict['model']} / {predict['features']} ({predict['predict_s']:.6f} s)")


def finish(splits, audit, selected, out=OUTPUT, models=MODELS):
    development = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    metrics = evaluate(selected, development, splits["test"], audit, out, models)
    summary = summarize(metrics, selected, audit)
    write_json(out / "summary.json", summary)
    write_report(metrics, selected, summary, out)


def main():
    splits, audit = prepare_cmu()
    with threadpool_limits(limits=1):
        selected = select_and_save(splits["train"], splits["validation"], OUTPUT)
        finish(splits, audit, selected)


if __name__ == "__main__":
    main()
