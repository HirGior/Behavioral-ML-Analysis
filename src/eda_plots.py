"""Static publication figures for the CMU report."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"H": "Удержание клавиши", "DD": "Интервал между нажатиями",
          "UD": "От отпускания до следующего нажатия"}
COLORS = {"H": "#26618c", "DD": "#a84d24", "UD": "#227465"}


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_all(df, tables, out):
    subjects = tables["subjects"]
    fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
    ax.bar(subjects.index, subjects.attempts, color=COLORS["H"])
    ax.tick_params(axis="x", labelrotation=90, labelsize=8)
    ax.set(title="Количество попыток каждого участника", xlabel="Участник CMU", ylabel="Попытки")
    save(fig, out / "participants.png")

    for family in LABELS:
        values = df.filter(regex=rf"^{family}\.").to_numpy().ravel()
        fig, (full, zoom) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        full.hist(values, bins=100, log=True, color=COLORS[family])
        full.set(title="Полный диапазон", ylabel="Измерения (лог. шкала)")
        limits = np.quantile(values, [.005, .995])
        zoom.hist(values, bins=60, range=tuple(limits), color=COLORS[family])
        zoom.set(title="Между квантилями 0,5% и 99,5%", ylabel="Измерения")
        for ax in (full, zoom):
            ax.set_xlabel("Время, с")
            if ax.get_xlim()[0] < 0 and family == "UD":
                ax.axvline(0, color="#242424", linestyle="--", linewidth=1)
        fig.suptitle(f"{family} · {LABELS[family]}")
        save(fig, out / f"distribution_{family}.png")

    corr = tables["correlations"]
    fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", interpolation="nearest")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
    ax.set_title("Корреляции между временными признаками")
    fig.colorbar(im, ax=ax, shrink=.75, label="Коэффициент Пирсона")
    save(fig, out / "correlations.png")

    selected = subjects.index[:5]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    positions = np.arange(len(selected))
    for i, family in enumerate(LABELS):
        means = tables["subject_means"].loc[selected, family]
        ax.bar(positions + (i - 1) * .25, means, width=.24, label=family, color=COLORS[family])
    ax.set_xticks(positions, selected)
    ax.set(title="Средние интервалы пяти участников CMU", xlabel="Участник", ylabel="Среднее время, с")
    ax.legend()
    save(fig, out / "participant_comparison.png")
