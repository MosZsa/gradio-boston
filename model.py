import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


# Папка проекта нужна для поиска файлов модели и таблицы независимо от места запуска
BASE_DIR = Path(__file__).resolve().parent

# Балл: входные признаки — порядок совпадает с обучением модели
FEATURES = ['RM', 'LSTAT', 'PTRATIO', 'TAX']


# Балл: сохранённая модель — загрузка через joblib.load
# Также загружаем данные для построения scatter и расчёта R²
# lru_cache позволяет прочитать файлы один раз, а не при каждом нажатии кнопки
@lru_cache(maxsize=1)
def load_data():
    model_path = BASE_DIR / 'models' / 'boston_linear_regression.joblib'
    data_path = BASE_DIR / 'data' / 'boston_plot_data.csv'
    info_path = BASE_DIR / 'models' / 'model_info.json'

    model = joblib.load(model_path)
    data = pd.read_csv(data_path)
    info = json.loads(info_path.read_text(encoding='utf-8'))

    # Порядок столбцов важен, поскольку у каждого признака свой коэффициент
    if info['features'] != FEATURES:
        raise ValueError('Признаки модели не совпадают с данными')

    X = data[FEATURES]   # Независимые переменные
    y = data['MEDV']     # Целевая переменная, стоимость жилья

    # Используем то же разбиение, что и во время обучения модели
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=info['test_size'],
        random_state=info['random_state'],
    )
    return model, X_train, X_test, y_train, y_test


# Проверяем значения из формы и собираем одну строку для model.predict
# DataFrame нужен, чтобы модель получила признаки с правильными названиями

def make_input(rm, lstat, ptratio, tax):
    values = [rm, lstat, ptratio, tax]
    limits = [(1, 15), (0, 100), (1, 50), (0, 1000)]
    checked = []

    for name, value, (lower, upper) in zip(FEATURES, values, limits):
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f'{name}: введите число') from None

        # Не принимаем пустые значения, бесконечность и числа вне заданного диапазона
        if not np.isfinite(number) or not lower <= number <= upper:
            raise ValueError(f'{name}: значение должно быть от {lower} до {upper}')
        checked.append(number)

    return pd.DataFrame([checked], columns=FEATURES)


# Балл: прогноз — вычисление MEDV по введённым значениям
# model.predict возвращает массив, поэтому берём его первый элемент

def predict(rm, lstat, ptratio, tax):
    model, *_ = load_data()
    values = make_input(rm, lstat, ptratio, tax)
    return float(model.predict(values)[0])


# Балл: формула — свободный член intercept_ и коэффициенты coef_
# LaTeX используется для отображения формулы в интерфейсе Gradio

def get_equation():
    model, *_ = load_data()
    equation = f'{model.intercept_:.2f}'

    # У каждого признака есть свой коэффициент из model.coef_
    for feature, coefficient in zip(FEATURES, model.coef_):
        sign = '+' if coefficient >= 0 else '-'
        equation += rf' {sign} {abs(coefficient):.2f} \cdot \mathrm{{{feature}}}'

    return r'$$\widehat{\mathrm{MEDV}} = ' + equation + '$$'


# Балл: R² — сравнение train и test
# R² = 1 означает идеальное совпадение прогнозов с фактическими значениями

def get_r2():
    model, X_train, X_test, y_train, y_test = load_data()
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    r2_train = r2_score(y_train, train_pred)
    r2_test = r2_score(y_test, test_pred)
    return float(r2_train), float(r2_test)
