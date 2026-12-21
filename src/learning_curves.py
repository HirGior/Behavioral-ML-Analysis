"""Balanced, nested CMU training subsets with a fixed session holdout."""
import json
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import ml
from .cmu_eda import IDS, ROOT
from .preprocessing import prepare_cmu, xy

OUT = ROOT / "results/learning_curves"
SIZES = (10, 20, 50, 100, 200, 300)
SEEDS = (42, 43, 44, 45, 46)
FIELDS = ("accuracy", "precision_macro", "recall_macro", "f1_macro",
          "correct", "incorrect", "fit_s", "predict_s")


def select_subjects(subjects):
    return sorted(np.random.RandomState(42).choice(sorted(set(subjects)), 5, replace=False).tolist())


def nested_order(development, seed):
    """Round-robin shuffled sessions and rows gives balanced prefixes."""
    rng = np.random.RandomState(seed)
    blocks = []
    for subject, group in development.groupby("subject", sort=True):
        sessions = rng.permutation(sorted(group.sessionIndex.unique()))
        positions = [rng.permutation(group.index[group.sessionIndex.eq(s)]) for s in sessions]
        blocks.append(pd.DataFrame({"index": np.array(positions).T.ravel(),
                                    "subject": subject, "rank": np.arange(len(group))}))
    return pd.concat(blocks, ignore_index=True)


def subset(development, order, size):
    return development.loc[order.loc[order["rank"] < size, "index"]].copy()


def aggregate(runs):
    return runs.groupby(["model", "attempts_per_subject"], sort=False)[list(FIELDS)].agg(
        ["mean", "std", "count"]).pipe(
            lambda frame: frame.set_axis(["_".join(c) for c in frame.columns], axis=1)).reset_index()


def experiment(development, test, parameters):
    records, predictions = [], []
    X_test, y_test = xy(test, "Full")
    classes = sorted(y_test.unique())
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            order = nested_order(development, seed)
            for size in SIZES:
                if size == 300 and seed != SEEDS[0]:
                    continue
                train = subset(development, order, size)
                X, y = xy(train, "Full")
                for r in parameters.itertuples():
                    pipe = ml.build(r.model, json.loads(r.parameters))
                    fit_s = ml.timed_fit(pipe, X, y)
                    pipe.predict(X.iloc[:min(32, len(X))])
                    start = perf_counter()
                    predicted = pipe.predict(X_test)
                    predict_s = perf_counter() - start
                    scores, _, _ = ml.score_test(y_test, predicted, classes)
                    run = {"model": r.model, "attempts_per_subject": size, "train_rows": len(X),
                           "seed": seed, "test_rows": len(test)}
                    records.append({**run, **scores, "fit_s": fit_s, "predict_s": predict_s})
                    predictions.append(test[IDS].assign(**run, predicted_subject=predicted))
                print(f"Отбор seed={seed}, попыток на участника={size} завершён.", flush=True)
    return pd.DataFrame(records), pd.concat(predictions, ignore_index=True)


def graphs(metrics, directory):
    from .comparison_plots import STYLE, NAMES, MODELS
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for field, filename, ylabel, factor in (
            ("accuracy", "accuracy", "Accuracy, %", 100),
            ("f1_macro", "macro_f1", "Macro F1, %", 100),
            ("fit_s", "fit_time", "Время обучения, с", 1),
        ):
            fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
            for model, group in metrics.groupby("model", sort=False):
                group = group.sort_values("attempts_per_subject")
                x = group.attempts_per_subject
                line, = ax.plot(x, group[field + "_mean"] * factor, marker="o",
                                label=NAMES[MODELS.index(model)])
                available = group[field + "_std"].notna()
                ax.errorbar(x[available], group.loc[available, field + "_mean"] * factor,
                            yerr=group.loc[available, field + "_std"] * factor,
                            fmt="none", capsize=3, color=line.get_color())
            if field == "accuracy":
                ax.axhline(20, linestyle="--", color="gray", label="Случайное угадывание — 20%")
            ax.set(xlabel="Обучающих попыток на участника", ylabel=ylabel, xticks=SIZES)
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=.2)
            fig.savefig(directory / f"{filename}.png", dpi=300)
            plt.close(fig)


def report(subjects, metrics, parameters):
    lines = ["# Влияние объёма обучения на распознавание участников CMU", "",
             "Участники выбраны RandomState(42).choice без возвращения из отсортированных 51 кодов. "
             "Выбор зафиксирован до оценки качества. Коды — " + ", ".join(subjects) + ".", "",
             "Сеансы 1–6 образуют источник обучения, сеансы 7–8 — неизменный тест из 500 попыток "
             "(по 100 на участника). Full содержит 31 временной признак. Метаданные исключены из X. "
             "Параметры перенесены из основного эксперимента Full, выбранного по validation. "
             "Таким образом, источник этих параметров уже включал данные выбранных участников.", "",
             "Для seed 42–46 отдельно перемешаны строки каждого сеанса и порядок шести сеансов. "
             "Префиксы чередующихся сеансов дают вложенные выборки, число строк каждого сеанса "
             "внутри участника различается максимум на одну. Одинаковые строки используются всеми моделями. "
             "Для 300 попыток используется единственный запуск с seed отбора 42. Random_state моделей — 42.", "",
             "StandardScaler обучается внутри Pipeline на текущей обучающей подвыборке. "
             "Для Random Forest масштабирование пропускается. Метрики вычислены по пяти классам, "
             "zero_division=0. Стандартное отклонение выборочное, ddof=1. "
             "Знак ± обозначает разброс по пяти отборам, а не доверительный интервал. "
             "Для 300 попыток стандартное отклонение отсутствует.", "",
             "Время измерено perf_counter на CPU в один поток. Fit включает масштабирование. "
             "После прогрева на первых 32 обучающих строках измерен один predict на 500 тестовых строках. "
             "Чтение файлов и расчёт метрик находятся за пределами таймера.", "",
             "| Модель | Параметры Full |", "|---|---|"]
    lines += [f"| {r.model} | {r.parameters} |" for r in parameters.itertuples()]
    lines += ["", "| Модель | Попыток/участника | Accuracy | Precision macro | Recall macro | F1 macro | Fit, с | Predict, с |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def value(r, field):
        mean, std = getattr(r, field + "_mean"), getattr(r, field + "_std")
        return f"{mean:.4f}" + (f" ± {std:.4f}" if pd.notna(std) else " (1 запуск)")
    for r in metrics.itertuples():
        lines.append(f"| {r.model} | {r.attempts_per_subject} | " +
                     " | ".join(value(r, f) for f in ("accuracy", "precision_macro", "recall_macro",
                                                     "f1_macro", "fit_s", "predict_s")) + " |")
    lines += ["", "## Наблюдаемые результаты", ""]
    for size in (10, 20, 300):
        group = metrics.loc[metrics.attempts_per_subject.eq(size)]
        best = group.loc[group.f1_macro_mean.idxmax()]
        lines.append(f"При {size} попытках наибольший средний Macro F1 у {best.model} — {best.f1_macro_mean:.4f}.")
    for model, group in metrics.groupby("model", sort=False):
        group = group.sort_values("attempts_per_subject")
        changes = group.f1_macro_mean.diff().to_numpy()[1:] * 100
        transitions = [f"{a}→{b}: {d:+.3f} п. п." for a, b, d in zip(SIZES[:-1], SIZES[1:], changes)]
        spread = group.loc[group.f1_macro_std.idxmax()]
        lines.append(f"{model}. Изменения среднего F1 — " + ", ".join(transitions) +
                     f". Наибольший SD — {spread.f1_macro_std:.4f} при {spread.attempts_per_subject} попытках.")
        first, last = group.iloc[0], group.iloc[-1]
        lines.append(f"Среднее время обучения {model} изменилось с {first.fit_s_mean:.6f} "
                     f"до {last.fit_s_mean:.6f} с, время предсказания — с {first.predict_s_mean:.6f} "
                     f"до {last.predict_s_mean:.6f} с при переходе от 10 к 300 попыткам.")
    lines += ["", "Приросты относятся к интервалам разной длины. Уменьшение положительного прироста "
              "описывает локальное замедление на этой выборке. По шести точкам нельзя установить универсальный "
              "порог достаточности данных. Повторения имеют общий тест и пересекающиеся обучающие данные. "
              "При максимальном объёме разброс по отборам оценить невозможно. "
              "Сравнение описательное, критерии статистической значимости не применялись. "
              "Пять выбранных участников и одна фиксированная фраза ограничивают обобщение результатов.", "",
              "Время зависит от нагрузки компьютера. Средние времена и их SD для каждого объёма приведены "
              "в таблице и metrics.csv. Количества правильных ответов и ошибок сохранены там же, "
              "индивидуальные запуски — в runs.csv, все прогнозы — в predictions.csv.", ""]
    lines += [f"![{name}](graphs/{name}.png)" for name in ("accuracy", "macro_f1", "fit_time")]
    return "\n\n".join(lines)


def main():
    splits, audit = prepare_cmu()
    subjects = select_subjects(splits["train"].subject)
    development = pd.concat([splits["train"], splits["validation"]])
    development = development[development.subject.isin(subjects)]
    test = splits["test"].loc[splits["test"].subject.isin(subjects)]
    parameters = pd.read_csv(ml.OUTPUT / "hyperparameters.csv")
    parameters = parameters.loc[parameters.features.eq("Full") & parameters.model.isin(ml.GRIDS)]
    runs, predictions = experiment(development, test, parameters)
    metrics = aggregate(runs)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("selected_subjects", pd.DataFrame({"subject": subjects})),
                        ("runs", runs), ("metrics", metrics), ("predictions", predictions)):
        table.to_csv(OUT / f"{name}.csv", index=False)
    ml.write_json(OUT / "summary.json", {"subjects": subjects, "dataset_md5": audit["md5"],
                  "seeds": SEEDS, "sizes": SIZES, "runs": len(runs), "test_rows": len(test),
                  "parameters": parameters[["model", "parameters"]].to_dict("records"),
                  "metrics": json.loads(metrics.to_json(orient="records"))})
    graphs(metrics, OUT / "graphs")
    (OUT / "report.md").write_text(report(subjects, metrics, parameters), encoding="utf-8")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
