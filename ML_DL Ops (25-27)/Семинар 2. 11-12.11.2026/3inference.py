"""Простой инференс без API: читаем строки из CSV и печатаем прогнозы.

Сначала: python pipeline.py
Затем:   python inference.py new_wine.csv
Используйте только доверенный model.pkl и то же окружение, что при обучении.
"""

import argparse
from pathlib import Path
import pickle

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"


def main():
    parser = argparse.ArgumentParser(description="Прогноз для строк из CSV-файла")
    parser.add_argument("input_csv", type=Path, help="Путь к CSV с входными колонками")
    args = parser.parse_args()
    if not args.input_csv.is_file():
        parser.error(f"CSV-файл не найден: {args.input_csv}")
    if not MODEL_PATH.is_file():
        parser.error(f"Модель не найдена: {MODEL_PATH}. Сначала запустите pipeline.py")

    # Загружаем уже обученную цепочку. Здесь нет fit и обучения модели.
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)

    # В CSV — исходные колонки, включая готовую alcohol_band, без target.
    data = pd.read_csv(args.input_csv)
    missing = [name for name in model.feature_names_in_ if name not in data.columns]
    if missing:
        raise ValueError(f"В данных не хватает колонок: {missing}")

    # Pipeline сам заполняет пропуски, масштабирует числа и кодирует категорию.
    result = pd.DataFrame({"predicted_class": model.predict(data)}, index=data.index)
    probabilities = model.predict_proba(data)
    for column, class_id in enumerate(model.classes_):
        result[f"probability_class_{class_id}"] = probabilities[:, column]

    print("Прочитано объектов:", len(data))
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
