"""Prepare unscaled keystroke features and audit the CMU session holdout."""

import argparse
from itertools import combinations
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .cmu_eda import CSV_PATH, IDS, ROOT, read_table, verify
from .features import FEATURE_COLUMNS
from .storage import COLUMNS, DATA_DIR

FEATURE_SETS = {
    "Full": FEATURE_COLUMNS,
    "Reduced": tuple(name for name in FEATURE_COLUMNS if name.startswith(("H.", "UD."))),
}
SESSIONS = {"train": (1, 2, 3, 4, 5), "validation": (6,), "test": (7, 8)}
OUTPUT = ROOT / "results/preprocessing"


def xy(rows, feature_set):
    """Return unscaled timing columns in CMU order and aligned subject labels."""
    return rows.loc[:, list(FEATURE_SETS[feature_set])], rows["subject"]


def model_pipeline(classifier):
    """Build an unfitted pipeline. Its future fit input must be training rows only."""
    if isinstance(classifier, RandomForestClassifier):
        scale = "passthrough"
    elif isinstance(classifier, (LogisticRegression, KNeighborsClassifier, SVC)):
        scale = StandardScaler()
    else:
        raise ValueError("Для этого классификатора не задан способ масштабирования.")
    return Pipeline([("scale", scale), ("classifier", classifier)])


def validate_rows(rows):
    if rows[IDS].isna().any().any() or rows.duplicated(IDS).any():
        raise ValueError("Пропуск или повтор в ключе (subject, sessionIndex, rep).")
    if not rows.empty and not np.isfinite(xy(rows, "Full")[0].to_numpy()).all():
        raise ValueError("Во временных признаках есть пропуск или бесконечность.")


def audit_cmu(source, splits):
    """Verify row keys, session boundaries, subjects, and the actual X/y returned."""
    validate_rows(source)
    if set(splits) != set(SESSIONS):
        raise ValueError("Требуются выборки train, validation и test.")
    subjects = set(source.subject)
    keys, sessions, sizes, comparisons = {}, {}, {}, {}
    for name, rows in splits.items():
        validate_rows(rows)
        keys[name] = set(rows[IDS].itertuples(index=False, name=None))
        sessions[name] = set(rows.sessionIndex)
        expected = source.loc[source.sessionIndex.isin(SESSIONS[name])]
        if sessions[name] != set(SESSIONS[name]) or not rows[IDS].equals(expected[IDS]):
            raise ValueError(f"{name}: нарушен состав строк или сеансов.")
        if len(subjects) != 51 or set(rows.subject) != subjects:
            raise ValueError(f"{name}: неполный состав участников CMU.")
        counts = rows.groupby("subject").size()
        if not counts.eq(50 * len(SESSIONS[name])).all():
            raise ValueError(f"{name}: неожиданное число попыток на участника.")
        sizes[name] = {}
        for variant, columns in FEATURE_SETS.items():
            X, y = xy(rows, variant)
            if tuple(X.columns) != columns or set(X.columns).intersection(IDS):
                raise ValueError(f"{name}/{variant}: состав или порядок признаков нарушен.")
            if not X.equals(expected.loc[:, list(columns)]) or not y.equals(expected.subject):
                raise ValueError(f"{name}/{variant}: изменены измерения или целевые метки.")
            sizes[name][variant] = list(X.shape)
    for left, right in combinations(SESSIONS, 2):
        repeated = keys[left] & keys[right]
        shared_sessions = sessions[left] & sessions[right]
        if repeated or shared_sessions:
            raise ValueError(f"{left}/{right}: пересечение записей или сеансов.")
        comparisons[f"{left}/{right}"] = {"shared_records": len(repeated),
                                          "shared_sessions": len(shared_sessions)}
    original_keys = set(source[IDS].itertuples(index=False, name=None))
    if set.union(*keys.values()) != original_keys:
        raise ValueError("Выборки не покрывают весь исходный набор.")
    return {"shapes": sizes, "pairwise_intersections": comparisons,
            "unique_records_covered": len(original_keys), "subjects_in_each_split": len(subjects),
            "metadata_excluded": True, "canonical_column_order": True, "raw_X_y_preserved": True}


def prepare_cmu(path=CSV_PATH):
    digest = verify(path.read_bytes())
    source = read_table(path)
    splits = {name: source.loc[source.sessionIndex.isin(indices)] for name, indices in SESSIONS.items()}
    checks = audit_cmu(source, splits)
    return splits, {"source": "CMU", "md5": digest, "target": "subject",
                    "split_by": "sessionIndex", "sessions": SESSIONS, **checks}


def prepare_volunteers(directory=DATA_DIR):
    """Read only local sessions, including partial ones; no holdout is assumed."""
    frames = []
    for path in sorted(directory.glob("*.csv")):
        frame = read_table(path)
        if not frame.empty:
            # The collector issues v001, v002, ...; reject a misplaced CMU CSV.
            if not frame.subject.str.fullmatch(r"v\d{3}").all():
                raise ValueError(f"{path.name}: ожидались коды участников из модуля сбора.")
            frames.append(frame)
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    validate_rows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Подготовка X и y без обучения классификаторов")
    parser.add_argument("source", choices=("cmu", "volunteers"), nargs="?", default="cmu")
    args = parser.parse_args(argv)
    if args.source == "cmu":
        splits, summary = prepare_cmu()
        counts = pd.DataFrame({name: rows.groupby("subject").size() for name, rows in splits.items()})
    else:
        rows = prepare_volunteers()
        counts = rows.groupby(["subject", "sessionIndex"]).size().to_frame("attempts")
        summary = {"source": "volunteers", "target": "subject", "split_by": None,
                   "rows": len(rows), "subjects": int(rows.subject.nunique()),
                   "subject_sessions": len(counts),
                   "shapes": {k: list(xy(rows, k)[0].shape) for k in FEATURE_SETS}}
    directory = OUTPUT / args.source
    directory.mkdir(parents=True, exist_ok=True)
    for filename, values in (("summary", summary), ("features", FEATURE_SETS)):
        (directory / f"{filename}.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    counts.to_csv(directory / "participants.csv")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
