"""Загружаем готовый Pipeline и оцениваем его на тестовых данных.

Сначала: python train_pipeline.py
Затем:   python evaluate_pipeline.py X_test.csv y_test.csv
Справка: python evaluate_pipeline.py --help
Файл pipeline.pkl по умолчанию ищется рядом с этим скриптом.
Используйте доверенный pickle-файл и то же окружение, что при обучении.
"""

import argparse
from pathlib import Path
import pickle

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description='Оценка сохранённого Pipeline без повторного обучения')
    parser.add_argument('features', type=Path, help='CSV с исходными признаками теста')
    parser.add_argument('targets', type=Path, help='CSV с правильными ответами в колонке target')
    parser.add_argument('--pipeline', type=Path, default=BASE_DIR / 'pipeline.pkl',
                        help='Путь к pickle-файлу с обученным Pipeline')
    args = parser.parse_args()

    for path in [args.features, args.targets, args.pipeline]:
        if not path.is_file():
            parser.error(f'Файл не найден: {path}')

    # Восстанавливаем уже обученную обработку и классификатор.
    # Этот скрипт не импортирует train_pipeline и не вызывает fit.
    with args.pipeline.open('rb') as file:
        pipeline = pickle.load(file)

    X_test = pd.read_csv(args.features)
    y_test = pd.read_csv(args.targets)['target']
    if len(X_test) != len(y_test):
        parser.error('Число строк с признаками и ответами должно совпадать')

    # Строки двух CSV должны соответствовать друг другу по порядку.
    # Вход остаётся исходным: пропуски и категории обработает сам Pipeline.
    predictions = pipeline.predict(X_test)
    print('Объектов в тесте:', len(y_test))
    print(f'Accuracy: {accuracy_score(y_test, predictions):.3f}')
    print(f'Macro F1: {f1_score(y_test, predictions, average="macro", zero_division=0):.3f}')

    labels = pipeline.classes_
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    print('Матрица ошибок: строки — правильные классы, колонки — прогнозы')
    print(pd.DataFrame(matrix,
                       index=[f'true_{label}' for label in labels],
                       columns=[f'pred_{label}' for label in labels]))
    print('Первые прогнозы:')
    print(pd.DataFrame({'correct': y_test, 'predicted': predictions})
          .head(5).to_string(index=False))


if __name__ == '__main__':
    main()
