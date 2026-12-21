"""Unified console entry point for the keystroke dynamics project."""

from src import artifacts, cmu_eda, comparison, experiment, ml, preprocessing, research_view, volunteers
from src import learning_curves


def choose_source():
    choice = input("Источник: 1 — CMU (Enter), 2 — добровольцы, 0 — назад: ").strip()
    if choice == "0":
        return None
    if choice in ("", "1"):
        return "cmu"
    if choice == "2":
        return "volunteers"
    raise ValueError("Выберите источник 1 или 2 либо 0 для возврата.")


def analyze():
    if not cmu_eda.CSV_PATH.is_file():
        raise FileNotFoundError(f"Отсутствует датасет {cmu_eda.CSV_PATH}. "
                                "Для загрузки: python -m src.cmu_eda --mirror")
    cmu_eda.main([])


def preprocess():
    source = choose_source()
    if source:
        preprocessing.main([source])


def demo():
    source = choose_source()
    if source:
        research_view.demonstrate("CMU" if source == "cmu" else source)


def main():
    actions = {
        "1": ("Сбор клавиатурного почерка", experiment.main),
        "2": ("Анализ датасета CMU", analyze),
        "3": ("Предварительная обработка данных", preprocess),
        "4": ("Обучение и тестирование ML-моделей", ml.main),
        "5": ("Просмотр результатов исследования", research_view.show_results),
        "6": ("Демонстрация распознавания пользователя", demo),
        "7": ("Эксперимент на собственных данных", volunteers.run),
        "8": ("Построение сравнительных графиков", comparison.main),
        "9": ("Анализ артефактов клавиатурного почерка", artifacts.main),
        "10": ("Исследование влияния объёма обучающей выборки", learning_curves.main),
    }
    while True:
        print("\nКлавиатурный почерк · Главное меню")
        for key, (title, _) in actions.items():
            print(f"{key}. {title}")
        print("0. Выход")
        try:
            choice = input("Выберите пункт: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            return
        if choice == "0":
            return
        if choice not in actions:
            print("Нет такого пункта. Введите число от 0 до 10.")
            continue
        try:
            actions[choice][1]()
        except (KeyboardInterrupt, EOFError):
            print("\nОперация прервана.")
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            print(f"Не удалось выполнить операцию. {error}")


if __name__ == "__main__":
    main()
