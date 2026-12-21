"""Reproduce the exploratory analysis of the original CMU timing table."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

import pandas as pd

from .features import FEATURE_COLUMNS, KEY_NAMES
from .storage import COLUMNS, DATA_DIR

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data/cmu/DSL-StrongPasswordData.csv"
OUTPUT = ROOT / "results/eda"
SOURCE = "https://www.cs.cmu.edu/~keystroke/"
CSV_URL = SOURCE + CSV_PATH.name
STAGE3_MIRROR = ("https://raw.githubusercontent.com/kevinmgamboa/keystroke_dynamics/"
                 "d1a3ca2df39497f3d0c1427ac7ad6e7403b429d1/" + CSV_PATH.name)
OFFICIAL_MD5 = "470235f96568f28f9ea0da62234ec857"
IDS = list(COLUMNS[:3])
FAMILIES = ("H", "DD", "UD")
# Three times rounded to four decimal places: 3 * half of the last place.
ROUNDING_TOLERANCE = 0.00015


def verify(data):
    digest = hashlib.md5(data, usedforsecurity=False).hexdigest()
    if digest != OFFICIAL_MD5:
        raise ValueError(f"MD5 файла {digest}, ожидалось {OFFICIAL_MD5}.")
    return digest


def obtain(path=CSV_PATH, url=CSV_URL):
    if path.exists():
        return verify(path.read_bytes())
    with urlopen(url, timeout=30) as response:
        data = response.read()
    digest = verify(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_bytes(data)
        # Publish only complete, verified bytes; preserve any existing file.
        try:
            os.link(temp_path, path)
        except FileExistsError:
            verify(path.read_bytes())
    finally:
        temp_path.unlink(missing_ok=True)
    return digest


def read_table(path):
    df = pd.read_csv(path)
    if tuple(df.columns) != COLUMNS:
        raise ValueError(f"{path.name}: названия или порядок столбцов отличаются от схемы CMU.")
    if not df.empty:
        if not pd.api.types.is_string_dtype(df["subject"].dtype):
            raise ValueError(f"{path.name}: ожидался текстовый код участника.")
        for col in IDS[1:]:
            if not pd.api.types.is_integer_dtype(df[col]):
                raise ValueError(f"{path.name}: ожидался целочисленный {col}.")
        for col in FEATURE_COLUMNS:
            if not pd.api.types.is_numeric_dtype(df[col]):
                raise ValueError(f"{path.name}: ожидался числовой признак {col}.")
    return df


def family_values(df, family):
    return df.filter(regex=rf"^{family}\.").to_numpy().ravel()


def analyze(df):
    timings = df.loc[:, FEATURE_COLUMNS]
    feature_stats = timings.agg(["count", "min", "max", "mean", "std"]).T.rename_axis("feature")
    family_stats = pd.DataFrame({
        family: pd.Series(family_values(df, family)).agg(["count", "min", "max", "median", "mean", "std"])
        for family in FAMILIES
    }).T.rename_axis("family")
    for stats in (feature_stats, family_stats):
        stats["count"] = stats["count"].astype(int)
    sessions = df.groupby(IDS[:2]).size().rename("attempts")
    subjects = sessions.groupby(level="subject").agg(["sum", "size"])
    subjects.columns = ["attempts", "sessions"]
    checks = []
    for left, right in zip(KEY_NAMES, KEY_NAMES[1:]):
        pair = f"{left}.{right}"
        residual = (df[f"DD.{pair}"] - df[f"H.{left}"] - df[f"UD.{pair}"]).abs()
        checks.append((pair, residual.count(), residual.max(),
                       (residual > ROUNDING_TOLERANCE + 1e-12).sum()))
    identity = pd.DataFrame(checks, columns=["pair", "checked", "max_abs_error_s", "violations"]).set_index("pair")
    ud = df.filter(regex=r"^UD\.")
    summary = {
        "rows": len(df), "columns": len(df.columns), "subjects": len(subjects),
        "session_indices": sorted(map(int, df["sessionIndex"].unique())),
        "subject_sessions": len(sessions), "attempts_per_subject_range": [int(subjects.attempts.min()), int(subjects.attempts.max())],
        "attempts_per_session_range": [int(sessions.min()), int(sessions.max())],
        "sessions_per_subject_range": [int(subjects.sessions.min()), int(subjects.sessions.max())],
        "missing_values": int(df.isna().sum().sum()), "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_attempt_ids": int(df.duplicated(IDS).sum()), "ud_values": int(ud.count().sum()),
        "negative_ud": int((ud < 0).sum().sum()), "rows_with_negative_ud": int((ud < 0).any(axis=1).sum()),
        "identity_checks": int(identity.checked.sum()), "identity_violations": int(identity.violations.sum()),
        "identity_atol_s": ROUNDING_TOLERANCE, "max_identity_error_s": float(identity.max_abs_error_s.max()),
    }
    schema = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum()}).rename_axis("column")
    means = pd.DataFrame({
        family: df.filter(regex=rf"^{family}\.").groupby(df.subject).mean().mean(axis=1)
        for family in FAMILIES
    })
    return summary, {"features": feature_stats, "families": family_stats, "subjects": subjects,
                     "sessions": sessions, "identity": identity, "schema": schema,
                     "subject_means": means, "correlations": timings.corr()}


def compare_volunteers(directory):
    results = []
    for path in sorted(directory.glob("*.csv")):
        try:
            frame = read_table(path)
        except (ValueError, pd.errors.ParserError) as error:
            results.append({"file": path.name, "compatible": False, "reason": str(error)})
        else:
            results.append({"file": path.name, "compatible": True, "rows": len(frame)})
    return results


def make_report(s, tables, files):
    families = tables["families"]
    lo, hi = s["attempts_per_subject_range"]
    first, last = s["attempts_per_session_range"]
    lines = [
        "# Исследование CMU Keystroke Dynamics", "",
        f"Файл `DSL-StrongPasswordData.csv` для этапа 3 получен с первого зеркала. "
        f"MD5 загруженного файла совпала с опубликованной CMU суммой `{OFFICIAL_MD5}`. "
        f"[Первоисточник CMU]({SOURCE}) · [Фактический адрес загрузки]({STAGE3_MIRROR})", "",
        f"Размер таблицы — {s['rows']} × {s['columns']}. Число участников — {s['subjects']}. "
        f"Сеансы пронумерованы от {min(s['session_indices'])} до {max(s['session_indices'])}. "
        f"Всего {s['subject_sessions']} пар «участник–сеанс». "
        f"Попыток на участника — {lo if lo == hi else f'{lo}–{hi}'}, на сеанс — "
        f"{first if first == last else f'{first}–{last}'}.", "",
        f"Пропущенных значений: {s['missing_values']}. Повторных полных строк: {s['duplicate_rows']}. "
        f"Повторных ключей (subject, sessionIndex, rep): {s['duplicate_attempt_ids']}.", "",
        "| Интервал | Измерений | Минимум, с | Максимум, с | Медиана, с | Среднее, с | Ст. отклонение, с |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in families.iterrows():
        lines.append(f"| {name} | {int(row['count'])} | {row['min']:.4f} | {row['max']:.4f} | {row['median']:.4f} | {row['mean']:.6f} | {row['std']:.6f} |")
    lines.extend(["", "Все позиции одной группы объединены. Стандартное отклонение выборочное (ddof=1).",
        f"Отрицательных UD: {s['negative_ud']} из {s['ud_values']} ({100*s['negative_ud']/s['ud_values']:.2f}%). "
        f"Они встречаются в {s['rows_with_negative_ud']} попытках "
        f"({100*s['rows_with_negative_ud']/s['rows']:.2f}%) и означают перекрытие нажатий.", "",
        f"Проверено {s['identity_checks']} троек DD, H, UD. Максимум |DD − H − UD| равен "
        f"{s['max_identity_error_s']:.7f} с. Расхождений сверх допуска {ROUNDING_TOLERANCE} с: {s['identity_violations']}. "
        "Допуск учитывает округление трёх величин до четырёх знаков после запятой.", "",
        "## Сопоставление с собственным сбором", "",
        "Проверены заголовки, порядок и типы заполненных столбцов. В обоих форматах измерения заданы в секундах. "
        "Схема включает Enter и различает регистр в Shift.r. Условия и способ измерения различаются.", "",
    ])
    for item in files:
        detail = f"{item['rows']} строк, схема совпадает" if item["compatible"] else item["reason"]
        lines.append(f"- `{item['file']}` — {detail}.")
    if not files:
        lines.append("Файлов добровольцев для сравнения пока нет.")
    lines += ["", "## Таблицы и графики", "",
              "Названия и типы всех столбцов приведены в [schema.csv](schema.csv), описания всех 31 признака в секундах — "
              "в [features.csv](features.csv). Число попыток по участникам и сеансам приведено в "
              "[subjects.csv](subjects.csv) и [sessions.csv](sessions.csv).", "",
              "Гистограммы включают полный диапазон значений. Увеличенный фрагмент рядом показывает центральные 99% "
              "наблюдений. На сравнительной диаграмме приведены первые пять кодов по алфавиту и средние по всем их попыткам и позициям. "
              "Матрица содержит коэффициенты корреляции Пирсона между отдельными признаками по всем попыткам.", ""]
    lines += [
        "![Число записей по участникам](participants.png)", "",
        "![Распределение удержаний H](distribution_H.png)", "",
        "![Распределение интервалов DD](distribution_DD.png)", "",
        "![Распределение интервалов UD](distribution_UD.png)", "",
        "![Корреляции 31 признака](correlations.png)", "",
        f"Для перехода i → e корреляция DD и UD равна "
        f"{tables['correlations'].loc['DD.i.e', 'UD.i.e']:.4f}. Эти два признака связаны "
        "соотношением DD = H + UD.", "",
        "![Средние временные характеристики пяти участников](participant_comparison.png)", "",
        "Средние по каждому участнику сохранены в [subject_means.csv](subject_means.csv). "
        "Различия между средними описывают выборку. Качество распознавания требует отдельного эксперимента.", "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Анализ исходного набора CMU")
    parser.add_argument("--download", action="store_true", help="получить CSV с сайта CMU, если файл отсутствует")
    parser.add_argument("--mirror", action="store_true", help="для загрузки использовать проверенное зеркало этапа 3")
    args = parser.parse_args(argv)
    if args.download or args.mirror:
        obtain(url=STAGE3_MIRROR if args.mirror else CSV_URL)
    if not CSV_PATH.is_file():
        parser.exit(1, "Отсутствует CSV. Запустите с --download.\n")
    digest = verify(CSV_PATH.read_bytes())
    df = read_table(CSV_PATH)
    summary, tables = analyze(df)
    volunteers = compare_volunteers(DATA_DIR)
    summary.update(source=SOURCE, csv_url=CSV_URL, stage3_download_url=STAGE3_MIRROR,
                   md5=digest, expected_md5=OFFICIAL_MD5, volunteers=volunteers)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(OUTPUT / f"{name}.csv")
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    from .eda_plots import plot_all
    plot_all(df, tables, OUTPUT)
    report = make_report(summary, tables, volunteers)
    (OUTPUT / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(tables["schema"].join(tables["features"]).to_string())


if __name__ == "__main__":
    main()
