import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
FEATURES = ['RM', 'LSTAT', 'PTRATIO', 'TAX']


# Балл: модель — обучение регрессии и сохранение в joblib
# Для повторяемости результатов используем test_size=0.3 и random_state=42

def train_model():
    data = pd.read_csv(BASE_DIR / 'data' / 'boston_plot_data.csv')  # Читает CSV в таблицу data

    X = data[FEATURES]  # Выбирает четыре признака
    y = data['MEDV']  # Берёт известную медианную стоимость
    X_train, X_test, y_train, y_test = train_test_split(  # Делит данные на обучение и тест
        X, y, test_size=0.3, random_state=42
    )

    # fit вычисляет коэффициенты линейной регрессии по обучающим данным
    model = LinearRegression()  # Создаёт модель линейной регрессии
    model.fit(X_train, y_train)

    # На тестовой части считаем ошибки и R²
    predictions = model.predict(X_test)
    info = {
        'features': FEATURES,
        'target': 'MEDV',
        'test_size': 0.3,
        'random_state': 42,
        'r2': float(r2_score(y_test, predictions)),
        'mae': float(mean_absolute_error(y_test, predictions)),
        'rmse': float(mean_squared_error(y_test, predictions) ** 0.5),
        'train_rows': len(X_train),
        'test_rows': len(X_test),
    }

    # joblib сохраняет обученную модель, JSON содержит параметры и метрики
    model_dir = BASE_DIR / 'models'
    model_dir.mkdir(exist_ok=True)
    joblib.dump(model, model_dir / 'boston_linear_regression.joblib')
    (model_dir / 'model_info.json').write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(f'R² test: {info["r2"]:.4f}')


if __name__ == '__main__':
    train_model()
