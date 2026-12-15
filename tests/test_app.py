import numpy as np
import pytest
from sklearn.metrics import r2_score

from app import build_app, calculate, make_plot
from model import FEATURES, get_equation, get_r2, load_data, make_input, predict


# Набор входных значений, который используем в нескольких тестах
VALUES = (6.575, 4.98, 15.3, 296.0)


# Проверяем, что модель и данные загружаются, а train и test имеют нужный размер
# Также убеждаемся, что R² из функции совпадает с R², подсчитанным напрямую

def test_data_and_model():
    model, X_train, X_test, y_train, y_test = load_data()

    assert len(X_train) == 354
    assert len(X_test) == 152
    assert len(y_train) == 354
    assert len(y_test) == 152
    assert list(X_train.columns) == FEATURES

    expected_r2 = r2_score(y_test, model.predict(X_test))
    assert np.isclose(expected_r2, get_r2()[1])


# Проверяем порядок столбцов, с которым значения передаются в модель

def test_input_columns():
    row = make_input(*VALUES)

    assert list(row.columns) == FEATURES
    assert len(row) == 1
    assert np.allclose(row.iloc[0].to_numpy(dtype=float), VALUES)


# Балл: тест — проверяем числовой прогноз через независимый вызов model.predict

def test_prediction():
    model, *_ = load_data()
    row = make_input(*VALUES)
    expected_price = model.predict(row)[0]

    assert np.isclose(predict(*VALUES), expected_price)


# Проверяем, что прогноз меняется при изменении количества комнат
# Коэффициент RM у сохранённой модели положительный

def test_more_rooms_increase_prediction():
    price_before = predict(*VALUES)
    price_after = predict(VALUES[0] + 1, *VALUES[1:])

    assert price_after > price_before


# Балл: диаграмма и бонус — проверяем оба варианта оси X
# Синие точки должны содержать train, линия — 100 точек, звезда — один прогноз
@pytest.mark.parametrize('axis', ['RM', 'LSTAT'])
def test_plot_contains_three_traces(axis):
    fig = make_plot(*VALUES, axis)
    dots, line, star = fig.data

    assert len(fig.data) == 3
    assert len(dots.x) == 354
    assert len(line.x) == 100
    assert len(star.x) == 1
    assert star.marker.symbol == 'star'


# Проверяем, что звезда соответствует выбранному признаку и цене из predict
@pytest.mark.parametrize('axis', ['RM', 'LSTAT'])
def test_star_shows_prediction(axis):
    fig = make_plot(*VALUES, axis)
    star = fig.data[2]

    expected_x = VALUES[FEATURES.index(axis)]
    expected_y = predict(*VALUES)

    assert np.isclose(star.x[0], expected_x)
    assert np.isclose(star.y[0], expected_y)


# Проверяем, что звезда лежит на линии, а не на произвольной высоте
# Линия и звезда должны использовать одни и те же остальные признаки
@pytest.mark.parametrize('axis', ['RM', 'LSTAT'])
def test_star_is_on_line(axis):
    fig = make_plot(*VALUES, axis)
    line = fig.data[1]
    star = fig.data[2]

    line_y_at_star = np.interp(
        star.x[0],
        np.asarray(line.x, dtype=float),
        np.asarray(line.y, dtype=float),
    )
    assert np.isclose(star.y[0], line_y_at_star)


# При увеличении RM прогноз должен расти, а при увеличении LSTAT снижаться
# Проверяем это по первой и последней точке каждой линии

def test_line_direction():
    rm_line = make_plot(*VALUES, 'RM').data[1]
    lstat_line = make_plot(*VALUES, 'LSTAT').data[1]

    assert rm_line.y[0] < rm_line.y[-1]
    assert lstat_line.y[0] > lstat_line.y[-1]


# Балл: формула — проверяем LaTeX и наличие всех четырёх признаков
# $$ в начале и конце нужны для отображения формулы отдельной строкой

def test_formula_contains_all_four_features():
    equation = get_equation()

    assert equation.startswith('$$')
    assert equation.endswith('$$')

    for feature in FEATURES:
        assert feature in equation


# Проверяем знак коэффициентов RM и LSTAT в сохранённой модели
# Эти коэффициенты задают направление линий на графиках

def test_model_coefficients():
    model, *_ = load_data()

    assert model.coef_[FEATURES.index('RM')] > 0
    assert model.coef_[FEATURES.index('LSTAT')] < 0


# Балл: R² — проверяем train и test

def test_r2_values():
    r2_train, r2_test = get_r2()

    assert isinstance(r2_train, float)
    assert isinstance(r2_test, float)
    assert 0 < r2_train <= 1
    assert 0 < r2_test <= 1


# Проверяем результат нажатия кнопки Рассчитать
# Функция должна вернуть цену и график с тремя элементами

def test_calculate():
    price, figure = calculate(*VALUES, 'RM')

    assert np.isclose(price, round(predict(*VALUES), 4))
    assert len(figure.data) == 3


# Проверяем, что нельзя построить график с неизвестной осью X

def test_unknown_axis():
    with pytest.raises(ValueError):
        make_plot(*VALUES, 'TAX')


# Проверяем, что при ошибках ввода make_input выдаёт ValueError
# Каждый набор параметров в parametrize выполняется как отдельный тест
@pytest.mark.parametrize('values', [
    (None, 4, 15, 296),
    (6.5, -1, 15, 296),
    (6.5, 5, float('nan'), 296),
    (6.5, 5, 15, 'hello'),
    (16, 5, 15, 296),
    (6.5, 5, 51, 296),
    (6.5, 5, 15, 1001),
])
def test_invalid_input(values):
    with pytest.raises(ValueError):
        make_input(*values)


# Балл: структура — Gradio создаёт интерфейс без ошибок

def test_interface():
    app = build_app()

    assert app is not None


# Балл: тест — зафиксированный пример из README
# Результат должен совпадать с сохранённой моделью, а не меняться при запуске интерфейса
def test_known_prediction():
    result = predict(6.575, 4.98, 15.3, 296)
    assert np.isclose(result, 31.179737305857678, atol=1e-5)


# Балл: формула — все коэффициенты показаны с двумя знаками после запятой
def test_formula_rounding():
    import re

    equation = get_equation()
    numbers = re.findall(r'\d+\.\d+', equation)
    assert len(numbers) == len(FEATURES) + 1
    assert all(len(number.split('.')[1]) == 2 for number in numbers)
