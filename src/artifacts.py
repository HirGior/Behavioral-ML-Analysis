"""Descriptive CMU timing audit using training-only thresholds and saved predictions."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .cmu_eda import IDS, ROOT, ROUNDING_TOLERANCE
from .features import FEATURE_COLUMNS
from .ml import write_json
from .preprocessing import SESSIONS, prepare_cmu

OUT = ROOT / "results/artifacts"
H = [c for c in FEATURE_COLUMNS if c.startswith("H.")]
DD = [c for c in FEATURE_COLUMNS if c.startswith("DD.")]
UD = [c for c in FEATURE_COLUMNS if c.startswith("UD.")]


def train_thresholds(train):
    if set(train.sessionIndex) != set(SESSIONS["train"]):
        raise ValueError("Для расчёта P99 требуются только сеансы 1–5.")
    return train[H + DD].quantile(.99, interpolation="linear").rename("train_p99_s")


def mark(rows, thresholds):
    hits = rows[thresholds.index].gt(thresholds)
    flags = rows[IDS].copy()
    flags["long_h"] = hits[H].sum(axis=1)
    flags["long_dd"] = hits[DD].sum(axis=1)
    flags["flagged"] = (flags.long_h + flags.long_dd) > 0
    flags["negative_ud"] = rows[UD].lt(0).sum(axis=1)
    residual = np.abs(rows[DD].to_numpy() - rows[H[:-1]].to_numpy() - rows[UD].to_numpy())
    flags["identity_violations"] = (residual > ROUNDING_TOLERANCE + 1e-12).sum(axis=1)
    flags["max_identity_error_s"] = residual.max(axis=1)
    return flags


def distribution(flags, by):
    grouped = flags.assign(has_h=flags.long_h.gt(0), has_dd=flags.long_dd.gt(0),
                           overlap=flags.negative_ud.gt(0)).groupby(by, sort=False)
    table = grouped.agg(attempts=("flagged", "size"), flagged=("flagged", "sum"),
                        with_long_h=("has_h", "sum"), with_long_dd=("has_dd", "sum"),
                        with_overlap=("overlap", "sum"), negative_ud=("negative_ud", "sum"),
                        identity_violations=("identity_violations", "sum"))
    table["with_both"] = table.with_long_h + table.with_long_dd - table.flagged
    table["flagged_pct"] = 100 * table.flagged / table.attempts
    return table.reset_index()


def group_scores(test, predictions):
    forest = predictions.loc[predictions.model.eq("RandomForest") & predictions.features.eq("Full")]
    joined = test.merge(forest[IDS + ["predicted_subject"]], on=IDS, how="outer",
                        validate="one_to_one", indicator=True)
    labels = sorted(test.subject.unique())
    if not joined._merge.eq("both").all() or not joined.predicted_subject.isin(labels).all():
        raise ValueError("Ключи тестовых попыток или метки предсказаний не совпадают.")
    scores = []
    for flagged, group in joined.groupby("flagged", sort=True):
        correct = int(group.subject.eq(group.predicted_subject).sum())
        present = sorted(group.subject.unique())
        scores.append({"flagged": bool(flagged), "attempts": len(group), "subjects": len(present),
                       "correct": correct, "accuracy": correct / len(group),
                       "macro_f1_all": f1_score(group.subject, group.predicted_subject, labels=labels,
                                                average="macro", zero_division=0),
                       "macro_f1_present": f1_score(group.subject, group.predicted_subject, labels=present,
                                                    average="macro", zero_division=0)})
    return pd.DataFrame(scores)


def make_report(s, t):
    a = s["totals"]
    lines = ["# Нетипичные интервалы при наборе строки CMU", "",
             f"Отмечено {a['flagged']} из {a['attempts']} попыток ({a['flagged_pct']:.2f}%). "
             "Для каждой из 11 позиций H и 10 переходов DD рассчитан собственный P99 с линейной интерполяцией "
             "по 12 750 тренировочным попыткам из сеансов 1–5. Все попытки проверены по этим фиксированным "
             "порогам. Строгое превышение хотя бы одного порога даёт одну отметку на попытку. "
             "Поэтому доля отмеченных попыток может превышать 1%. [Пороги в секундах](tables/thresholds.csv)", "",
             "| Выборка | Всего | Отмечено | Доля, % | Есть длинное H | Есть длинное DD | Оба |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in t["splits"].itertuples():
        lines.append(f"| {r.split} | {r.attempts} | {r.flagged} | {r.flagged_pct:.2f} | "
                     f"{r.with_long_h} | {r.with_long_dd} | {r.with_both} |")
    subjects = t["subjects"].sort_values("flagged", ascending=False)
    lines += ["", f"Свыше P99 оказались {s['long_h_intervals']} удержаний и {s['long_dd_intervals']} "
              f"интервалов между нажатиями. Одновременное превышение по H и DD встретилось "
              f"в {a['with_both']} попытках. Наибольшее число отметок у "
              f"{subjects.iloc[0].subject} ({subjects.iloc[0].flagged} из 400) и "
              f"{subjects.iloc[1].subject} ({subjects.iloc[1].flagged} из 400). Меньше всего у "
              f"{subjects.iloc[-1].subject} ({subjects.iloc[-1].flagged} из 400). "
              "[Все участники](tables/subjects.csv) · [Участники по сеансам](tables/subject_sessions.csv)", "",
              "![Число отмеченных попыток в каждом сеансе](graphs/sessions.png)", "",
              "## Крайние значения и перекрытия", "",
              "| Семейство | Минимум, с | Признак | Максимум, с | Признак |",
              "|---|---:|---|---:|---|"]
    for family in ("H", "DD", "UD"):
        e = t["extrema"].loc[t["extrema"].feature.str.startswith(family + ".")]
        low, high = e.loc[e.min_s.idxmin()], e.loc[e.max_s.idxmax()]
        lines.append(f"| {family} | {low.min_s:.4f} | {low.feature} | {high.max_s:.4f} | {high.feature} |")
    lines += ["", "Гистограмма показывает все отдельные интервалы DD выше P99 своей позиции. "
              "Интервал DD включает удержание предыдущей клавиши. Интервал от её отпускания до "
              "следующего нажатия измеряет UD. "
              f"Среди превышений DD медиана равна {s['long_dd_median_s']:.4f} с. "
              "[Экстремумы с ключами попыток](tables/extrema.csv)", "",
              "![Распределение длинных интервалов DD](graphs/long_pauses.png)", "",
              f"Отрицательных UD — {a['negative_ud']} из {s['identity_checks']} переходов, в "
              f"{a['with_overlap']} попытках. Это означает нажатие следующей клавиши до отпускания "
              "предыдущей. Перекрытие само по себе не входит в критерий отметки.", "",
              f"Проверено {s['identity_checks']} равенств DD = H + UD с абсолютным допуском "
              f"{ROUNDING_TOLERANCE} с на округление. Нарушений — {a['identity_violations']}. "
              f"Максимальный численный остаток — {s['max_identity_error_s']:.3g} с.", "",
              "## Распознавание в сеансах 7–8", "",
              "Сохранённые прогнозы Random Forest / Full сопоставлены по участнику, сеансу и номеру попытки. "
              "Основной Macro F1 усреднён по всем 51 классам CMU, неопределённые значения приняты за 0, "
              "как в исходном эксперименте. Дополнительно приведён Macro F1 по фактически представленным "
              "истинным классам каждой группы.", "",
              "| Группа | Попыток | Участников | Верно | Accuracy, % | Macro F1 (51) | Macro F1 (представленные) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in t["test_groups"].itertuples():
        group = "Нетипичные" if r.flagged else "Обычные"
        lines.append(f"| {group} | {r.attempts} | {r.subjects} | {r.correct} | {r.accuracy*100:.2f} | "
                     f"{r.macro_f1_all:.6f} | {r.macro_f1_present:.6f} |")
    ordinary, flagged = t["test_groups"].itertuples(index=False)
    lines += ["", "![Точность по группам](graphs/test_accuracy.png)", "",
              f"Разница Accuracy (нетипичные минус обычные) — {100*(flagged.accuracy-ordinary.accuracy):+.2f} п. п. "
              "Accuracy взвешивает попытки, тогда как Macro F1 даёт одинаковый вес классам. "
              f"В отмеченной группе представлены {flagged.subjects} из 51 участников. Разный состав и частоты "
              "классов ограничивают сравнение двух групп. Эти числа не устанавливают влияние длительных "
              "интервалов на вероятность ошибки.", "",
              "## Интерпретация", "",
              "Данные показывают редкие относительно тренировочного распределения интервалы. "
              "Индивидуальный темп, остановка во время ввода или особенности регистрации — возможные "
              "объяснения. Временная таблица не позволяет установить причину конкретного события. "
              "Все попытки сохранены. [Разметка каждой попытки](tables/attempts.csv)", ""]
    return "\n".join(lines)


def plot(pauses, sessions, groups, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    def save(fig, name):
        fig.savefig(directory / name, dpi=300, facecolor="white")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    ax.hist(pauses, bins=np.geomspace(pauses.min(), pauses.max(), 38), log=True, color="#225984")
    ax.set_xscale("log")
    ax.set(title="Интервалы DD выше порога своей пары клавиш", xlabel="DD, с (логарифмическая шкала)",
           ylabel="Число интервалов (лог. шкала)")
    save(fig, "long_pauses.png")
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    bars = ax.bar(sessions.sessionIndex, sessions.flagged, color="#225984")
    ax.bar_label(bars, padding=2)
    ax.set(xticks=sessions.sessionIndex, xlabel="Номер сеанса", ylabel="Количество попыток",
           title="Попытки с превышением хотя бы одного порога H или DD", ylim=(0, sessions.flagged.max()*1.14))
    save(fig, "sessions.png")
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    labels = [("Нетипичные" if r.flagged else "Обычные") + f"\n(n = {r.attempts})" for r in groups.itertuples()]
    bars = ax.bar(labels, 100*groups.accuracy, width=.55, color=["#225984", "#a64d24"])
    ax.bar_label(bars, labels=[f"{v:.2f}%" for v in groups.accuracy*100], padding=3)
    ax.set(ylabel="Верные ответы, %", ylim=(0, 100), title="Random Forest / Full · тестовые попытки CMU")
    save(fig, "test_accuracy.png")


def main():
    splits, audit = prepare_cmu()
    thresholds = train_thresholds(splits["train"])
    rows = pd.concat(splits.values()).sort_index()
    flags = pd.concat([mark(part, thresholds).assign(split=name) for name, part in splits.items()])
    tables = {"attempts": flags, "thresholds": thresholds.rename_axis("feature").reset_index()}
    for name, by in (("splits", "split"), ("sessions", "sessionIndex"), ("subjects", "subject"),
                     ("subject_sessions", ["subject", "sessionIndex"])):
        tables[name] = distribution(flags, by)
    groups = group_scores(flags.loc[flags.split.eq("test")], pd.read_csv(ROOT / "results/ml/predictions.csv"))
    tables["test_groups"] = groups
    extrema = []
    for column in FEATURE_COLUMNS:
        values = rows[column]
        low, high = rows.loc[values.idxmin()], rows.loc[values.idxmax()]
        extrema.append({"feature": column, "min_s": values.min(), "max_s": values.max(),
                        **{f"min_{k}": low[k] for k in IDS}, **{f"max_{k}": high[k] for k in IDS}})
    tables["extrema"] = pd.DataFrame(extrema)
    dd_values = rows[DD].to_numpy()
    pauses = dd_values[dd_values > thresholds.loc[DD].to_numpy()]
    totals = distribution(flags.assign(dataset="CMU"), "dataset").iloc[0].to_dict()
    summary = {"dataset_md5": audit["md5"], "threshold_sessions": SESSIONS["train"], "quantile": .99,
               "interpolation": "linear", "flag_rule": "any H or DD strictly above its training P99",
               "identity_atol_s": ROUNDING_TOLERANCE, "identity_checks": len(rows)*len(DD),
               "max_identity_error_s": float(flags.max_identity_error_s.max()),
               "long_dd_intervals": len(pauses), "long_h_intervals": int(flags.long_h.sum()),
               "long_dd_median_s": float(np.median(pauses)),
               "totals": totals, "splits": tables["splits"].to_dict("records"),
               "test_groups": groups.to_dict("records")}
    directory = OUT / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)
    plot(pauses, tables["sessions"], groups, OUT / "graphs")
    write_json(OUT / "summary.json", summary)
    report = make_report(summary, tables)
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
