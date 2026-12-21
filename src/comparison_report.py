"""Render the comparison from unrounded source values."""

from .comparison_plots import number


def make_report(t, checks):
    models = t["models"]
    main = models[models.model != "Dummy"]
    forest = main[(main.model == "RandomForest") & (main.features == "Full")].iloc[0]
    sessions = t["sessions"]
    rf_sessions = sessions[(sessions.model == "RandomForest") & (sessions.features == "Full")].iloc[0]
    participants = t["participants"]
    highest = participants[participants.f1 == participants.f1.max()]
    lowest = participants[participants.f1 == participants.f1.min()]
    pairs = t["confused_pairs"]
    importance = t["importance"]
    fit = main.loc[main.fit_s.idxmin()]
    predict = main.loc[main.predict_s.idxmin()]
    summary = {
        "dataset": "CMU", "validation_winner": forest.to_dict(),
        "best_subjects_by_f1": highest.to_dict("records"), "worst_subjects_by_f1": lowest.to_dict("records"),
        "most_confused_pairs": pairs.head(5).to_dict("records"), "winner_sessions": rf_sessions.to_dict(),
        "reduced_minus_full_pp": t["reduction"].to_dict("records"),
        "top_importances": importance.head(5).to_dict("records"),
        "fastest_fit_main": fit[["model", "features", "fit_s"]].to_dict(),
        "fastest_predict_main": predict[["model", "features", "predict_s"]].to_dict(),
        "checks": checks,
    }
    lines = ["# Сравнение моделей идентификации по клавиатурному почерку", "",
             f"Победитель по валидации — Random Forest / Full. На тесте верно распознано "
             f"{forest.correct} из {forest.correct + forest.incorrect} попыток "
             f"({number(forest.accuracy*100)}%). Макро-F1 составил {number(forest.f1_macro, 4)} "
             f"после {number(forest.validation_f1_macro, 4)} на валидации.", "",
             "Валидация проводилась на сеансе 6 после обучения на сеансах 1–5. Тестовые оценки "
             "получены на сеансах 7–8 после переобучения с выбранными параметрами на сеансах 1–6. "
             "Сравнение этих оценок описывает разницу между двумя этапами протокола. "
             "Для текущего отчёта использованы сохранённые результаты.", "",
             "## Качество и вычислительные затраты", "",
             "| Модель | Признаки | Accuracy тест, % | Макро-F1 валидация | Макро-F1 тест | Обучение, с | Предсказание, мс |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in models.itertuples():
        lines.append(f"| {r.model} | {r.features} | {number(100*r.accuracy)} | "
                     f"{number(r.validation_f1_macro, 4)} | {number(r.f1_macro, 4)} | "
                     f"{number(r.fit_s, 3)} | {number(r.predict_s*1000, 3)} |")
    lines += ["", f"Среди основных конфигураций на обучение меньше всего времени потребовала "
              f"{fit.model} / {fit.features} ({number(fit.fit_s, 4)} с). Быстрее всего тестовый пакет "
              f"обработала {predict.model} / {predict.features} ({number(predict.predict_s*1000, 2)} мс, "
              f"макро-F1 {number(predict.f1_macro, 4)}). Случайному лесу / Full понадобилось "
              f"{number(forest.predict_s / predict.predict_s, 1)} раза больше времени на пакет, "
              f"при преимуществе {number(100*(forest.f1_macro - predict.f1_macro))} п. п. по макро-F1.",
              "", "Время относится к одному измерению на CPU в один поток. Обучение включало 15 300 попыток; "
              "одним вызовом predict обрабатывались 5 100 попыток после прогрева на 32 тренировочных строках. "
              "Эти времена характеризуют пакетный режим на использованной машине.", "",
              "![Доля верных ответов](graphs/accuracy.png)", "", "![Макро-F1](graphs/macro_f1.png)", "",
              "![Время обучения](graphs/fit_time.png)", "", "![Время предсказания](graphs/prediction_time.png)", "",
              "## Исключение интервалов DD", "",
              "Full содержит 31 признак (H, DD, UD), Reduced — 21 (H, UD). На EDA равенство DD = H + UD "
              "подтвердилось для всех 204 000 переходов. Для каждой версии параметры подобраны отдельно. "
              "Изменения ниже относятся к конфигурациям целиком. Знак соответствует Reduced минус Full.", "",
              "| Модель | Δ Accuracy тест, п. п. | Δ макро-F1 тест, п. п. | Δ макро-F1 валидация, п. п. |",
              "|---|---:|---:|---:|"]
    for r in t["reduction"].itertuples():
        lines.append(f"| {r.model} | {number(r.accuracy_delta_pp, 3)} | {number(r.f1_macro_delta_pp, 3)} | "
                     f"{number(r.validation_f1_macro_delta_pp, 3)} |")
    reductions = t["reduction"].set_index("model").f1_macro_delta_pp
    lines += ["", f"На тесте наибольшее снижение макро-F1 наблюдалось у {reductions.idxmin()} "
              f"({number(abs(reductions.min()), 3)} п. п.), наименьшее — у {reductions.idxmax()} "
              f"({number(abs(reductions.max()), 3)} п. п.).",
              "", "![Макро-F1 по выборкам](graphs/validation_test.png)", "",
              "## Тестовые сеансы", "",
              "| Модель | Признаки | Сеанс 7, % | Сеанс 8, % | Δ Accuracy, п. п. |", "|---|---|---:|---:|---:|"]
    for r in sessions.itertuples():
        lines.append(f"| {r.model} | {r.features} | {number(r.accuracy_7*100)} | {number(r.accuracy_8*100)} "
                     f"| {number(r.delta_8_minus_7_pp)} |")
    lines += ["", f"В каждом сеансе на участника приходится 50 попыток. Для случайного леса / Full число "
              f"верных ответов изменилось с {rf_sessions.correct_7} до {rf_sessions.correct_8} "
              f"при {rf_sessions.attempts_7} попытках на сеанс. Различие видно и при одинаковом "
              "составе классов; по этим данным его причину установить нельзя.", "",
              "## Участники и направления ошибок случайного леса", "",
              "По каждому участнику оценены 100 попыток. Полнота показывает долю верно узнанных попыток "
              "этого участника. Индивидуальный F1 также учитывает ложные отнесения к нему чужих попыток.", "",
              "| Участник | Верно из 100 | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|"]
    for frame in (highest, participants.head(3)):
        for r in frame.itertuples():
            lines.append(f"| {r.subject} | {r.correct} | {number(r.precision, 4)} | {number(r.recall, 4)} | {number(r.f1, 4)} |")
    lines += ["", "В таблице приведены все участники с максимальным F1 и три с наименьшим F1. "
              "На рисунке показаны все 51 в порядке возрастания F1 по колонкам слева направо.", "",
              "![F1 по участникам](graphs/participant_f1.png)", "", "![Матрица ошибок](graphs/confusion.png)", "",
              "Строки матрицы — истинные участники, столбцы — предсказанные. Цвет показывает число попыток; "
              "корневая цветовая шкала делает редкие ошибки различимыми. Для ранжирования пар сложены ошибки "
              "обоих направлений. Каждый ошибочный ответ входит в одну пару.", "",
              "| A | Б | A → Б | Б → A | Всего ошибок |", "|---|---|---:|---:|---:|"]
    for r in pairs.head(3).itertuples():
        lines.append(f"| {r.a} | {r.b} | {r.a_to_b} | {r.b_to_a} | {r.total} |")
    n = int(pairs.head(3).total.sum())
    lines += ["", f"Три наиболее частые пары дают {n} из {forest.incorrect} ошибок "
              f"({number(100*n/forest.incorrect)}%). Разбивка по направлениям позволяет различить "
              "систематическую ошибку в одну сторону и взаимную путаницу.", "",
              "## Важность признаков случайного леса", "",
              "Использованы нормированные доли суммарного снижения неоднородности в узлах обученных деревьев (MDI). "
              "Ведущие признаки в сохранённой модели:", ""]
    for r in importance.head(5).itertuples():
        lines.append(f"- `{r.feature}` — {number(r.importance*100)}%.")
    lines += ["", "Связанные H, DD и UD могут разделять важность между собой. Эти доли описывают использование "
              "признаков конкретным лесом; они не устанавливают причинность или индивидуальный вклад в тестовую accuracy.",
              "", "![Важность всех 31 признака](graphs/feature_importance.png)", "",
              "## Проверка и границы выводов", "",
              f"Из {checks['predictions_checked']} сохранённых предсказаний восстановлены тестовые метрики и "
              "матрицы ошибок всех девяти конфигураций. Индивидуальные оценки леса сверены с classification report, "
              "валидационные — с таблицей выбранных параметров, порядок 31 признака — с метаданными Pipeline. "
              "Для всех графиков использованы те же значения, что и в [итоговых таблицах](tables/). "
              "Времена взяты из исходного замера. Сравнение описательное, статистические критерии не применялись.", ""]
    return summary, "\n".join(lines)
