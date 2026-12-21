"""Read-only views for saved experiment results and single-record recognition."""

import json
from random import randrange
from time import perf_counter

import joblib
import pandas as pd

from . import preprocessing, volunteers
from .cmu_eda import CSV_PATH, ROOT
from .features import FEATURE_COLUMNS


def show_results(root=ROOT):
    results = root / "results"
    for filename in ("metrics.csv", "summary.json"):
        if not (results / "ml" / filename).is_file():
            raise FileNotFoundError(f"Отсутствуют сохранённые результаты CMU: {results / 'ml' / filename}. "
                                    "Полный эксперимент доступен в пункте 4.")
    metrics = pd.read_csv(results / "ml/metrics.csv")
    summary = json.loads((results / "ml/summary.json").read_text(encoding="utf-8"))
    columns = {"model": "Модель", "features": "Набор", "accuracy": "Accuracy", "f1_macro": "Macro F1",
               "fit_s": "Обучение, с", "predict_s": "Прогноз, с", "correct": "Верно", "incorrect": "Ошибок"}
    print("\nCMU · тестовые сеансы 7 и 8")
    print(metrics.loc[:, list(columns)].rename(columns=columns).to_string(
        index=False, float_format=lambda x: f"{x:.6f}"))
    best = summary["validation_winner"]
    print(f"Лучшая конфигурация по validation: {best['model']} / {best['features']} "
          f"(Macro F1 {best['validation_f1_macro']:.6f}).")
    print(f"На тесте: Accuracy {best['accuracy']:.6f}, Macro F1 {best['f1_macro']:.6f}, "
          f"верно {best['correct']}, ошибок {best['incorrect']}.")
    for label, relative in (("Отчёт по моделям", "ml/report.md"), ("Аналитический отчёт", "comparison/report.md"),
                            ("Сравнительные графики", "comparison/graphs"), ("Отчёт и графики EDA", "eda"),
                            ("Отчёт по добровольцам", "volunteers/report.md")):
        path = results / relative
        print(f"{label}: {path}" + ("" if path.exists() else " (пока отсутствует)"))


def demo_data(source, root=ROOT):
    """Return a fitted local bundle and held-out rows from the same population."""
    filename = "RandomForest_Full.joblib"
    if source == "CMU":
        path = root / "models" / filename
    elif source == "volunteers":
        # A later insufficient-data audit may follow a completed run. Look up
        # run-specific models with finished results, never a global CMU model.
        candidates = sorted((root / "models/volunteers").glob("*/" + filename), reverse=True)
        path = next((p for p in candidates if
                     (root / "results/volunteers" / p.parent.name / "metrics.csv").is_file()), None)
        if path is None:
            raise ValueError("Нет обученной модели добровольцев с завершённым экспериментом. "
                             "Пункт 7 проверит наличие двух участников с полными сеансами 1–3.")
    else:
        raise ValueError("Неизвестный источник данных.")
    if not path.is_file():
        raise FileNotFoundError(f"Отсутствует обученная модель: {path}")
    bundle = joblib.load(path)
    meta = bundle["metadata"]
    if (meta["dataset"] != source or meta["model"] != "RandomForest" or meta["feature_set"] != "Full"
            or tuple(meta["feature_names"]) != FEATURE_COLUMNS):
        raise ValueError("Модель не соответствует выбранному источнику или составу Full.")
    if source == "CMU":
        splits, audit = preprocessing.prepare_cmu(root / "data/cmu" / CSV_PATH.name)
        if audit["md5"] != meta["md5"]:
            raise ValueError("Контрольная сумма CMU расходится с метаданными модели.")
        rows = splits["test"]
    else:
        data, audit = volunteers.audit_files(root / "data/volunteers")
        if audit["file_errors"] or audit["invalid_id_rows"]:
            raise ValueError("Проверьте файлы добровольцев с помощью пункта 7.")
        known = set(meta["classes"]).intersection(audit["eligible_subjects"])
        rows = data.loc[data.subject.isin(known) & data.sessionIndex.eq(3)]
    if rows.empty:
        raise ValueError("Нет тестовых попыток для зарегистрированных участников этой модели.")
    if set(rows.sessionIndex).intersection(meta["refit_sessions"]):
        raise ValueError("Тестовые сеансы пересекаются с сеансами обучения.")
    if not set(rows.subject).issubset(bundle["pipeline"].classes_):
        raise ValueError("В тестовой выборке есть метки, отсутствующие у обученной модели.")
    return bundle, rows


def recognize(bundle, rows, position):
    if not 0 <= position < len(rows):
        raise ValueError(f"Номер записи должен быть от 1 до {len(rows)}.")
    X, y = preprocessing.xy(rows.iloc[[position]], "Full")
    start = perf_counter()
    predicted = bundle["pipeline"].predict(X)[0]
    elapsed_ms = (perf_counter() - start) * 1000
    return y.iloc[0], predicted, elapsed_ms


def demonstrate(source, root=ROOT):
    population = "CMU" if source == "CMU" else "собственного эксперимента"
    print(f"Демонстрация классификации среди зарегистрированных участников {population}. "
          "Неизвестных пользователей модель не распознаёт.")
    bundle, rows = demo_data(source, root)
    choice = input(f"Номер тестовой записи (1–{len(rows)}, Enter — случайная): ").strip()
    if choice and not choice.isdecimal():
        raise ValueError("Введите целый номер записи или нажмите Enter.")
    pos = int(choice) - 1 if choice else randrange(len(rows))
    actual, predicted, ms = recognize(bundle, rows, pos)
    row = rows.iloc[pos]
    print(f"Запись {pos + 1}, сеанс {row.sessionIndex}, попытка {row.rep}.")
    print(f"Фактический участник: {actual}\nПредсказанный участник: {predicted}")
    print(f"Результат: {'верно' if actual == predicted else 'ошибка'}. "
          f"Время predict для одной записи: {ms:.3f} мс.")
