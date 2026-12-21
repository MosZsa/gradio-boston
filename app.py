    """Прогноз стоимости жилья в Бостоне и график линейной регрессии"""

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from model import get_equation, get_r2, load_data, make_input, predict


# Начальные значения полей формы
DEFAULT_VALUES = (6.575, 4.98, 15.3, 296.0)


# Балл: диаграмма — реальные цены из train, линия регрессии и точка прогноза
# По оси X можно выбрать RM или LSTAT, по оси Y всегда находится MEDV

def make_plot(rm, lstat, ptratio, tax, axis):
        """Строит график цен и отмечает звёздочкой значение на прямой

    Параметры:
        rm — среднее число комнат
        lstat — доля населения с низким социально-экономическим статусом, %
        ptratio — число учеников на одного учителя
        tax — налог на имущество на каждые 10 000 долларов стоимости
        axis — признак по оси X, RM или LSTAT

    Возвращает:
        go.Figure — график с ценами из обучающей выборки и прямой регрессии
        При наведении на звёздочку виден и прогноз по всем четырём полям

    Исключения:
        ValueError — если выбрана неизвестная ось или неверно заполнено поле
    """

    if axis not in ('RM', 'LSTAT'):
        raise ValueError('Выберите RM или LSTAT')

    model, X_train, _, y_train, _ = load_data()
    values = make_input(rm, lstat, ptratio, tax)
    point_x = float(values[axis].iloc[0])
    full_price = predict(rm, lstat, ptratio, tax)
    
    # исправление: раньше при изменении TAX прямая смещалась вместе со звёздочкой
    # line_data = pd.concat([values] * len(x_values), ignore_index=True)
    # теперь для прямой берём начальные значения остальных трёх признаков
    start_values = make_input(*DEFAULT_VALUES)
    # исправление: раньше при RM = 10 прямая удлинялась и менялся масштаб
    # x_min = min(float(X_train[axis].min()), point_x)
    # x_max = max(float(X_train[axis].max()), point_x)

    # берём весь допустимый диапазон поля из правил проверки в make_input
    x_min, x_max = (1, 15) if axis == 'RM' else (0, 100)
    x_values = np.linspace(x_min, x_max, 100)
    x_values = np.linspace(x_min, x_max, 100)


    line_data = pd.concat([start_values] * len(x_values), ignore_index=True)
    line_data[axis] = x_values
    line_y = model.predict(line_data)
    
    # Исправление: раньше высота звёздочки была полным прогнозом
    # point_y = predict(rm, lstat, ptratio, tax)

    # x0 и y0 — координаты звёздочки при открытии формы
    x0 = float(start_values[axis].iloc[0])
    y0 = float(model.predict(start_values)[0])

    # k показывает, на сколько меняется цена при увеличении признака на единицу
    k = float(model.coef_[start_values.columns.get_loc(axis)])

    # от начальной цены отсчитываем изменение вдоль прямой
    point_y = k * (point_x - x0) + y0
    
    # Границы включают данные и линию вместе с точкой.
    x_pad = (x_max - x_min) * 0.05
    y_min = min(float(y_train.min()), float(line_y.min()))
    y_max = max(float(y_train.max()), float(line_y.max()))
    y_pad = max((y_max - y_min) * 0.05, 1.0)
    
    figure = go.Figure()

    # Синие точки показывают настоящие цены из обучающей выборки
    figure.add_trace(go.Scatter(
        x=X_train[axis],
        y=y_train,
        mode='markers',
        name='Данные',
        marker={'color': '#2878b5', 'size': 7, 'opacity': 0.5},
    ))

    # Оранжевая линия показывает, как меняется прогноз при изменении одной переменной
    figure.add_trace(go.Scatter(
        x=x_values,
        y=line_y,
        mode='lines',
        name='Линия регрессии',
        line={'color': '#f28c28', 'width': 3},
    ))

    # Звёздочка показывает значение на фиксированном срезе
    figure.add_trace(go.Scatter(
        x=[point_x],
        y=[point_y],
        mode='markers',
        name='Точка на срезе',
        marker={'symbol': 'star', 'color': '#ce303b', 'size': 19},
        hovertemplate=(
            f'{axis}: %{{x:.2f}}<br>'
            'На срезе: %{y:.2f}<br>'
            f'Полный прогноз: {full_price:.2f}<extra></extra>'
        )
    ))

    figure.update_layout(
        xaxis_title=axis,
        yaxis_title='MEDV, тыс $',
        xaxis_range=[x_min - x_pad, x_max + x_pad],
        yaxis_range=[y_min - y_pad, y_max + y_pad],
        template='plotly_white',
        height=450,
        margin={'l': 30, 'r': 15, 't': 35, 'b': 40},
    )
    return figure


# Балл: запрос — по значениям полей вычисляем MEDV и обновляем график
# Если значение поля неправильное, показываем сообщение в интерфейсе

def calculate(rm, lstat, ptratio, tax, axis):
      """Пересчитывает стоимость жилья и обновляет график

    Параметры:
        rm, lstat, ptratio, tax — значения четырёх полей формы
        axis — признак по оси X, на полный прогноз выбор оси не влияет

    Возвращает:
        tuple — прогноз в тысячах долларов с округлением до четырёх знаков
        и график Plotly для выбранной оси

    Исключения:
        gr.Error — показывает в форме сообщение о неверном вводе или выборе оси
    """
    try:
        price = predict(rm, lstat, ptratio, tax)
        figure = make_plot(rm, lstat, ptratio, tax, axis)
    except ValueError as error:
        raise gr.Error(str(error)) from error

    return round(price, 4), figure


# Балл: структура — поля ввода, результат, диаграмма, R² и формула
# Возвращаем Blocks, чтобы приложение можно было запускать и проверять в тестах

def build_app():
 """Создаёт форму Gradio с начальными значениями и осью LSTAT

    При изменении поля, переключении оси или нажатии кнопки
    функция calculate обновляет цену и график

    Возвращает:
        gr.Blocks — приложение с формой, графиком, уравнением и значениями R²
    """
    start_price, start_plot = calculate(*DEFAULT_VALUES, 'LSTAT')
    r2_train, r2_test = get_r2()

    with gr.Blocks(title='Линейная регрессия Бостон') as app:
        gr.Markdown('# Линейная регрессия Бостон')

        with gr.Row():
            with gr.Column(scale=1):
                rm = gr.Number(label='RM — среднее число комнат', value=DEFAULT_VALUES[0])
                lstat = gr.Number(label='LSTAT — доля населения, %', value=DEFAULT_VALUES[1])
                ptratio = gr.Number(label='PTRATIO — учеников на учителя', value=DEFAULT_VALUES[2])
                tax = gr.Number(label='TAX — ставка налога на имущество', value=DEFAULT_VALUES[3])
                axis = gr.Radio(['LSTAT', 'RM'], label='Признак по оси X', value='LSTAT')
                button = gr.Button('Рассчитать', variant='primary')

            with gr.Column(scale=2):
                result = gr.Number(
                    label='Стоимость жилья, тыс $',
                    value=start_price,
                    interactive=False,
                )
                graph = gr.Plot(value=start_plot, label='График')
                gr.Markdown(
                    'Звёздочка — значение на линии при начальных значениях '
                    'остальных признаков. Полный прогноз учитывает все поля '
                    'и может отличаться. Оба значения видны при наведении.'
                )

        # Балл: формула — коэффициенты модели с округлением до двух знаков
        gr.Markdown('## Уравнение регрессии')
        gr.Markdown(get_equation())

        # Балл: R² — качество на тестовой выборке и для сравнения на train
        gr.Markdown(f'R² test: **{r2_test:.4f}**  |  R² train: **{r2_train:.4f}**')

        # Кнопка пересчитывает цену, а выбор оси меняет изображение графика
        inputs = [rm, lstat, ptratio, tax, axis]
        outputs = [result, graph]
        button.click(calculate, inputs=inputs, outputs=outputs)
        axis.change(calculate, inputs=inputs, outputs=outputs)

        # Пересчёт происходит и после изменения любого числового поля
        for field in (rm, lstat, ptratio, tax):
            field.change(calculate, inputs=inputs, outputs=outputs)

    return app


# При запуске файла напрямую открываем Gradio на локальном компьютере
if __name__ == '__main__':
    build_app().launch()
