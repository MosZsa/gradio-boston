# Gradio Бостон

Приложение предсказывает `MEDV` по четырём признакам `RM`, `LSTAT`, `PTRATIO`, `TAX`

## Запуск

Windows 11, Python 3.11 или 3.12, VS Code

Открыть папку проекта в терминале VS Code и выполнить

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Адрес — http://127.0.0.1:7860

## Пример значений

- RM — 6.575
- LSTAT — 4.98
- PTRATIO — 15.3
- TAX — 296

Результат — примерно 31.18 тыс. долларов

## Файлы

- `app.py` — интерфейс, обработка ввода и график
- `model.py` — загрузка модели, прогноз, уравнение и R²
- `train_model.py` — обучение и сохранение модели
- `models/boston_linear_regression.joblib` — обученная модель
- `models/model_info.json` — параметры обучения и метрики
- `data/boston_plot_data.csv` — данные для обучения и графиков, формат CSV
- `requirements.txt` — зависимости
- `tests/test_app.py` — тесты

Модель загружается через `joblib.load()` в функции `load_data()` файла `model.py`

## Тесты

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
