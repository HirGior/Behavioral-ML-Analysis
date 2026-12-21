"""Audit local collection and evaluate known volunteers across recording sessions."""

from datetime import datetime, timezone
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import ml
from .cmu_eda import IDS, ROOT, read_table
from .features import FEATURE_COLUMNS, validate_seconds
from .preprocessing import FEATURE_SETS
from .storage import COLUMNS, DATA_DIR, REPETITIONS

SESSIONS = (1, 2, 3)
ALL_REPS = set(range(1, REPETITIONS + 1))
OUT = ROOT / "results/volunteers"
MODELS = ROOT / "models/volunteers"
PARAMETERS = ml.OUTPUT / "hyperparameters.csv"


def audit_files(directory):
    files = sorted(directory.glob("*.csv"))
    frames, errors, reserved = [], {}, set()
    schema_compatible = True if files else None
    for path in files:
        try:
            frame = read_table(path)
        except (ValueError, OSError) as exc:
            errors[path.name] = str(exc)
            schema_compatible = False
            continue
        # A header-only file from the collector reserves a real session index.
        match = re.fullmatch(r"(v\d{3})-(\d+)\.csv", path.name)
        if match:
            key = (match[1], int(match[2]))
            reserved.add(key)
            if not (frame.subject.eq(key[0]) & frame.sessionIndex.eq(key[1])).fillna(False).all():
                errors[path.name] = "Идентификаторы строк расходятся с именем файла."
        if not frame.empty:
            frames.append(frame)
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    values = rows.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    invalid = []
    for timings in values:
        try:
            validate_seconds(timings)
        except ValueError:
            invalid.append(True)
        else:
            invalid.append(False)
    # One row may fail multiple checks; count it once for session eligibility.
    bad_id = (~rows.subject.astype("string").str.fullmatch(r"v\d{3}", na=False)
              | ~rows.rep.isin(ALL_REPS) | ~rows.sessionIndex.gt(0))
    invalid_row = bad_id | np.asarray(invalid, dtype=bool) | rows.duplicated(IDS, keep=False)
    groups = rows.groupby(IDS[:2]).groups
    sessions = []
    complete = {}
    for subject, index in sorted(reserved.union(groups)):
        positions = groups.get((subject, index), [])
        reps = set(rows.loc[positions, "rep"]) & ALL_REPS
        bad = int(invalid_row.loc[positions].sum())
        ok = reps == ALL_REPS and len(positions) == REPETITIONS and bad == 0
        sessions.append({"subject": subject, "session": int(index), "attempts": len(positions),
                         "missing_reps": sorted(map(int, ALL_REPS - reps)), "invalid_rows": bad,
                         "complete": bool(ok)})
        if ok:
            complete.setdefault(subject, set()).add(index)
    subjects = sorted({s["subject"] for s in sessions})
    missing = {s: sorted(set(SESSIONS) - complete.get(s, set())) for s in subjects}
    eligible = [s for s in subjects if not missing[s]]
    dd = values[:, 1::3]
    ud = values[:, 2::3]
    residual = np.abs(dd - values[:, :-1:3] - ud)
    finite_residual = residual[np.isfinite(residual)]
    audit = {
        "source": "volunteers", "files": [p.name for p in files], "file_errors": errors,
        "rows_read": len(rows), "subjects": len(subjects), "sessions": sessions,
        "schema_compatible": schema_compatible, "columns_expected": len(COLUMNS),
        "missing_values": int(rows.isna().sum().sum()), "duplicate_rows": int(rows.duplicated().sum()),
        "duplicate_attempt_ids": int(rows.duplicated(IDS).sum()), "invalid_id_rows": int(bad_id.sum()),
        "invalid_timing_rows": sum(invalid), "negative_ud": int((ud < 0).sum()),
        "finite_identity_checks": len(finite_residual),
        "max_identity_error_s": float(finite_residual.max()) if finite_residual.size else None,
        "eligible_subjects": eligible, "missing_or_incomplete_sessions": missing,
        "minimum_subjects": 2, "reps_per_session": REPETITIONS, "train_sessions": [1, 2],
        "test_sessions": [3],
    }
    return rows, audit


def fixed_parameters(path):
    selected = pd.read_csv(path, usecols=["model", "features", "parameters"])
    expected = {(name, variant) for name in ml.GRIDS for variant in FEATURE_SETS} | {("Dummy", "Full")}
    pairs = set(selected[["model", "features"]].itertuples(index=False, name=None))
    if len(selected) != len(expected) or pairs != expected:
        raise ValueError("Таблица CMU должна содержать восемь основных конфигураций и Dummy / Full.")
    return selected


def report(audit):
    schema = {True: "совпадает", False: "не подтверждена", None: "нет файлов для проверки"}
    lines = ["# Эксперимент с добровольцами", "",
             f"CSV-файлов — {len(audit['files'])}, участников с зарегистрированными сеансами — "
             f"{audit['subjects']}, прочитано попыток — {audit['rows_read']}.",
             f"Пропущенных значений — {audit['missing_values']}, полных дубликатов — "
             f"{audit['duplicate_rows']}, повторных ключей попыток — {audit['duplicate_attempt_ids']}.",
             f"Схема CMU из {len(COLUMNS)} столбцов — {schema[audit['schema_compatible']]}. "
             f"Строк с ошибками временных признаков — {audit['invalid_timing_rows']}, отрицательных UD — "
             f"{audit['negative_ud']}. Проверенных конечных троек H, DD, UD — {audit['finite_identity_checks']}.", "",
             "| Участник | Сеанс | Попыток | Завершён |", "|---|---:|---:|---|"]
    for s in audit["sessions"]:
        lines.append(f"| {s['subject']} | {s['session']} | {s['attempts']} | {'да' if s['complete'] else 'нет'} |")
    lines += ["", "Для оценки нужны минимум два участника, у каждого по 20 корректных попыток "
              "в каждом из сеансов 1, 2 и 3. Сеансы 1 и 2 используются для обучения, сеанс 3 — для теста.", ""]
    for name, error in audit["file_errors"].items():
        lines.append(f"- Ошибка в файле {name} — {error}")
    if audit["status"] == "completed":
        run = audit["run"]
        lines += [f"Обучающих попыток — {audit['train_rows']}, тестовых — {audit['test_rows']}. "
                  f"[Метрики девяти конфигураций]({run}/metrics.csv) · "
                  f"[Матрицы ошибок]({run}/confusion_matrices/)"]
    else:
        lines.append("Обучение не проводилось. " + ("Исправьте ошибки чтения или идентификаторов."
                     if audit["status"] == "invalid_data" else "Недостаточно завершённых сеансов."))
        lines.append("")
        for subject, missing in audit["missing_or_incomplete_sessions"].items():
            if missing:
                lines.append(f"- {subject}: требуются завершённые сеансы {', '.join(map(str, missing))}.")
        additional = max(0, 2 - audit["subjects"])
        if additional:
            lines.append(f"- Число дополнительных участников — {additional}. Каждому нужны сеансы 1, 2 и 3.")
    return "\n".join(lines) + "\n"


def run(directory=DATA_DIR, out=OUT, models=MODELS, parameters=PARAMETERS):
    rows, audit = audit_files(directory)
    out.mkdir(parents=True, exist_ok=True)
    if audit["file_errors"] or audit["invalid_id_rows"]:
        audit["status"] = "invalid_data"
    elif len(audit["eligible_subjects"]) < 2:
        audit["status"] = "insufficient_data"
    else:
        cohort = rows[rows.subject.isin(audit["eligible_subjects"])]
        train = cohort[cohort.sessionIndex.isin([1, 2])]
        test = cohort[cohort.sessionIndex.eq(3)]
        selected = fixed_parameters(parameters)
        # A previous completed run remains identifiable if the collection changes.
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        with threadpool_limits(limits=1):
            ml.evaluate(selected, train, test, audit, out / run_id, models / run_id)
        selected.to_csv(out / run_id / "hyperparameters.csv", index=False)
        audit.update(status="completed", run=run_id, train_rows=len(train), test_rows=len(test))
    ml.write_json(out / "summary.json", audit)
    text = report(audit)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return audit


if __name__ == "__main__":
    run()
