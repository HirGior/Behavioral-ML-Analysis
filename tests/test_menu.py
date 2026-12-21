import os
import subprocess
import sys

import pandas as pd
import pytest

import main as app
from src import research_view as view


def interact(monkeypatch, *entries):
    answers = iter(entries)
    def read(_prompt):
        answer = next(answers)
        if isinstance(answer, BaseException):
            raise answer
        return answer
    monkeypatch.setattr("builtins.input", read)
    app.main()


def test_menu_dispatch_and_return(monkeypatch, capsys):
    calls = []
    for module, name, key in [(app.experiment, "main", 1), (app.cmu_eda, "main", 2),
                              (app.preprocessing, "main", 3), (app.ml, "main", 4),
                              (view, "show_results", 5), (view, "demonstrate", 6),
                              (app.volunteers, "run", 7), (app.comparison, "main", 8),
                              (app.artifacts, "main", 9), (app.learning_curves, "main", 10)]:
        monkeypatch.setattr(module, name, lambda *args, k=key: calls.append((k, args)))
    monkeypatch.setattr(app.cmu_eda, "CSV_PATH", view.ROOT / "main.py")
    interact(monkeypatch, "x", "1", "2", "3", "2", "4", "5", "6", "1", "7", "8", "9", "10", "0")
    assert calls == [(1, ()), (2, ([],)), (3, (["volunteers"],)), (4, ()), (5, ()),
                     (6, ("CMU",)), (7, ()), (8, ()), (9, ()), (10, ())]
    assert "Нет такого пункта" in capsys.readouterr().out


def test_missing_files_and_interruptions_return_to_menu(tmp_path, monkeypatch, capsys):
    view_results = view.show_results
    monkeypatch.setattr(app.cmu_eda, "CSV_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(view, "show_results", lambda: view_results(tmp_path))
    monkeypatch.setattr(view, "demonstrate", lambda source: view.demo_data(source, tmp_path))
    def interrupt():
        raise KeyboardInterrupt
    monkeypatch.setattr(app.ml, "main", interrupt)
    interact(monkeypatch, "2", "5", "6", "1", "6", "2", "4", "3", "invalid", "6", "0", EOFError())
    output = capsys.readouterr().out
    for message in ("Отсутствует датасет", "Отсутствуют сохранённые результаты", "Отсутствует обученная модель",
                    "Нет обученной модели добровольцев", "Операция прервана", "Выберите источник", "Выход."):
        assert message in output


def test_demo_predict_receives_only_ordered_timing_columns():
    rows = pd.DataFrame([{**dict.fromkeys(view.FEATURE_COLUMNS, .1), "subject": "s002",
                          "sessionIndex": 7, "rep": 1}])
    class Predictor:
        def predict(self, X):
            assert tuple(X.columns) == view.FEATURE_COLUMNS
            assert X.shape == (1, 31)
            return ["s003"]
    bundle = {"pipeline": Predictor()}
    actual, predicted, ms = view.recognize(bundle, rows, 0)
    assert (actual, predicted) == ("s002", "s003") and ms >= 0
    with pytest.raises(ValueError, match="Номер записи"):
        view.recognize(bundle, rows, -1)


def test_read_only_menu_real_saved_files(tmp_path):
    root = view.ROOT
    if not all(p.is_file() for p in (root / "models/RandomForest_Full.joblib",
                                     view.CSV_PATH, root / "results/ml/predictions.csv")):
        pytest.skip("Требуются сохранённые модель и результаты CMU.")
    run = subprocess.run([sys.executable, str(root / "main.py")], cwd=tmp_path,
                         input="5\n6\n1\n1\n0\n", capture_output=True, encoding="utf-8", timeout=60,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"}, check=True)
    assert not run.stderr
    assert "верно 4415, ошибок 685" in run.stdout
    pred = pd.read_csv(root / "results/ml/predictions.csv")
    first = pred[(pred.model == "RandomForest") & (pred.features == "Full")].iloc[0]
    assert f"Фактический участник: {first.subject}" in run.stdout
    assert f"Предсказанный участник: {first.predicted_subject}" in run.stdout
    assert "Время predict для одной записи" in run.stdout
    assert run.stdout.count("Главное меню") == 3


def test_analysis_preprocessing_and_graphs_from_menu(tmp_path, monkeypatch, capsys):
    if not view.CSV_PATH.is_file() or not (app.ml.MODELS / "RandomForest_Full.joblib").is_file():
        pytest.skip("Требуются локальные артефакты эксперимента.")
    monkeypatch.setattr(app.cmu_eda, "OUTPUT", tmp_path / "eda")
    monkeypatch.setattr(app.preprocessing, "OUTPUT", tmp_path / "preprocessing")
    monkeypatch.setattr(app.comparison, "OUT", tmp_path / "comparison")
    run_volunteers = app.volunteers.run
    monkeypatch.setattr(app.volunteers, "run", lambda: run_volunteers(
        tmp_path / "empty", tmp_path / "volunteers", tmp_path / "models"))
    interact(monkeypatch, "2", "3", "1", "7", "8", "0")
    assert (tmp_path / "eda/report.md").is_file()
    assert (tmp_path / "preprocessing/cmu/summary.json").is_file()
    assert len(list((tmp_path / "comparison/graphs").glob("*.png"))) == 8
    assert (tmp_path / "volunteers/summary.json").is_file()
    assert "Недостаточно завершённых сеансов" in capsys.readouterr().out
    assert not (tmp_path / "models").exists()
