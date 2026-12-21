"""Обучаем Pipeline и сохраняем его вместе с тестовыми данными.

Запуск: python train_pipeline.py
Зависимости: conda install numpy pandas scikit-learn
Рядом со скриптом появятся pipeline.pkl, X_test.csv и y_test.csv.
"""

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent


def prepare_dataset(random_state=42):
    """Один раз добавляем к Wine категорию и воспроизводимые пропуски."""
    wine = load_wine(as_frame=True)
    data = wine.data.copy()
    data['alcohol_band'] = pd.cut(
        data['alcohol'], [-np.inf, 12, 13, np.inf],
        labels=['low', 'medium', 'high']).astype(object)
    rng = np.random.default_rng(random_state)
    for column in ['proline', 'malic_acid']:
        missing_rows = rng.choice(data.index, size=10, replace=False)
        data.loc[missing_rows, column] = np.nan
    data.loc[[0, 8], 'proline'] = np.nan
    missing_categories = rng.choice(data.index, size=5, replace=False)
    data.loc[missing_categories, 'alcohol_band'] = np.nan
    data['target'] = wine.target
    return data


def main():
    dataset = prepare_dataset()
    X = dataset.drop(columns='target')
    y = dataset['target']

    # Сначала split. Медианы и масштабы ещё не вычислялись.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)

    numeric_columns = [name for name in X.columns if name != 'alcohol_band']
    category_columns = ['alcohol_band']

    numeric_pipeline = Pipeline([
        ('fill', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ('fill', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ('numbers', numeric_pipeline, numeric_columns),
        ('category', categorical_pipeline, category_columns)
    ])
    pipeline = Pipeline([
        ('prepare', preprocessor),
        ('model', LogisticRegression(max_iter=1000, C=1.0))
    ])

    # Одна команда обучает обработку и классификатор только на train.
    pipeline.fit(X_train, y_train)
    val_predictions = pipeline.predict(X_val)
    print(f'Validation accuracy: {accuracy_score(y_val, val_predictions):.3f}')
    print(f'Validation macro F1: {f1_score(y_val, val_predictions, average="macro"):.3f}')

    # Сохраняем весь объект, включая обученные imputer, scaler и encoder.
    with (BASE_DIR / 'pipeline.pkl').open('wb') as file:
        pickle.dump(pipeline, file)

    # Сырые признаки и ответы сохраняем в одном порядке, без индексов CSV.
    # На test пока не считаем метрики: это сделает второй скрипт.
    X_test.to_csv(BASE_DIR / 'X_test.csv', index=False)
    y_test.to_frame('target').to_csv(BASE_DIR / 'y_test.csv', index=False)
    print('Сохранены pipeline.pkl, X_test.csv и y_test.csv в:', BASE_DIR)


if __name__ == '__main__':
    main()
