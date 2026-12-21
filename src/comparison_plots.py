"""Print-ready figures for the CMU comparison, using the exported table values."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FuncFormatter
import numpy as np

from .comparison import MODELS

BLUE, RUST = "#225984", "#A64D24"
NAMES = ["Логистическая регрессия", "Метод соседей", "Метод опорных векторов", "Случайный лес"]
SETS = ["Полный (31)", "Сокращённый (21)"]
STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
         "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True}


def number(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def grid(ax):
    ax.grid(axis="x", color="#dddddd", linewidth=.6)


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=300)
    plt.close(fig)


def paired(ax, frame, labels, legend, xlabel, *, logarithmic=False):
    """Two horizontally oriented dot series in the exact row order of frame."""
    y = np.arange(len(frame))
    for i, (color, marker) in enumerate(((BLUE, "o"), (RUST, "s"))):
        ax.scatter(frame.iloc[:, i], y + (i - .5) * .32, color=color, marker=marker,
                   label=legend[i], s=40, zorder=3)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(y) - .5, -.5)
    if logarithmic:
        ax.set_xscale("log")
        ax.set_xlabel(xlabel + " (логарифмическая шкала)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    else:
        ax.set_xlabel(xlabel)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, frameon=False, fontsize=9)
    grid(ax)


def draw(t, directory):
    directory.mkdir(parents=True, exist_ok=True)
    main = t["models"].loc[t["models"].model != "Dummy"]
    with plt.rc_context(STYLE):
        for field, name, title, xlabel, factor, log in (
            ("accuracy", "accuracy", "Точность идентификации на тесте", "Верные ответы, %", 100, False),
            ("f1_macro", "macro_f1", "Макро-F1 на тесте", "Макро-F1, %", 100, False),
            ("fit_s", "fit_time", "Обучение на 15 300 попытках", "Время, с", 1, True),
            ("predict_s", "prediction_time", "Предсказание для 5 100 попыток", "Время, мс", 1000, True),
        ):
            frame = main.pivot(index="model", columns="features", values=field).loc[MODELS, ["Full", "Reduced"]]
            fig, ax = plt.subplots(figsize=(7, 3.25), layout="constrained")
            fig.suptitle(title)
            paired(ax, frame * factor, NAMES, SETS, xlabel, logarithmic=log)
            save(fig, directory, name)

        fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
        frame = main.set_index(["model", "features"]).loc[[(m, f) for m in MODELS for f in ("Full", "Reduced")]]
        labels = [NAMES[MODELS.index(m)] + (" · 31" if f == "Full" else " · 21") for m, f in frame.index]
        fig.suptitle("Качество на валидационной и тестовой выборках")
        paired(ax, frame[["validation_f1_macro", "f1_macro"]] * 100, labels,
               ["Валидация", "Тест"], "Макро-F1, %")
        save(fig, directory, "validation_test")

        matrix = t["confusion"]
        fig, ax = plt.subplots(figsize=(9.4, 9.0), layout="constrained")
        image = ax.imshow(matrix, cmap="Blues", norm=PowerNorm(.5, vmin=0, vmax=matrix.to_numpy().max()),
                          interpolation="nearest", aspect="equal")
        short = [s[1:].lstrip("0").zfill(2) for s in matrix.index]
        ax.set_xticks(np.arange(len(short)), short, rotation=90, fontsize=8)
        ax.set_yticks(np.arange(len(short)), short, fontsize=8)
        ax.tick_params(length=2, pad=2)
        ax.set(title="Матрица ошибок случайного леса · полный набор",
               ylabel="Истинный участник", xlabel="Предсказанный участник (02 = s002)")
        fig.colorbar(image, ax=ax, shrink=.72, fraction=.035,
                     ticks=[0, 1, 5, 10, 25, 50, 75, 100], label="Число попыток")
        save(fig, directory, "confusion")

        ranked = t["participants"]
        fig, axes = plt.subplots(1, 3, figsize=(7.1, 5.2), sharex=True, layout="constrained")
        for ax, block in zip(axes, np.array_split(np.arange(len(ranked)), 3)):
            part = ranked.iloc[block]
            ax.scatter(part.f1 * 100, part.subject, color=BLUE, s=22)
            ax.invert_yaxis()
            ax.set(xticks=[0, 50, 100], xlim=(-2, 104), xlabel="F1, %")
            grid(ax)
        fig.suptitle("F1 каждого участника · случайный лес, полный набор")
        save(fig, directory, "participant_f1")

        ranked = t["importance"]
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 5.2), sharex=True, layout="constrained")
        for ax, block in zip(axes, np.array_split(np.arange(len(ranked)), 2)):
            part = ranked.iloc[block]
            ax.barh(part.feature, part.importance * 100, color=BLUE, height=.65)
            ax.invert_yaxis()
            ax.set(xlabel="Доля важности, %", xlim=(0, ranked.importance.max() * 105))
            grid(ax)
        fig.suptitle("Важность признаков случайного леса по снижению неоднородности")
        save(fig, directory, "feature_importance")
