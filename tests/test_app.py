import pytest
from model import get_equation, get_r2, make_input, predict

# rel (relative) — относительный допуск: 1e-3 означает 0,1% от ожидаемого значения.
# Дробные результаты могут немного отличаться из-за округления.
# Допуск не даст тесту упасть из-за такой разницы.
def test_initial_prediction():
    """Проверяет прогноз для начальных значений."""
    result = predict(6.575, 4.98, 15.3, 296)  # Передаём признаки модели; прогноз сохраняется в result
    assert result == pytest.approx(31.179737305857678, rel=1e-3)  # Проверяем прогноз с допуском 0,1% от ожидаемого
    # rel нужен просто для того, чтобы тест не падал,
    # потому что полученный результат может отличаться от ожидаемого
    # на какое-то небольшое значение, например на несколько тысячных.
    # Здесь rel=1e-3 задаёт допустимую разницу: одну тысячную от ожидаемого.
    # Если разница в пределах допуска, тест проходит, если больше — падает.
    # Например, при ожидаемом 31.1797: 31.18 проходит, а 32 — нет.
    # 32 не проходит, потому что отличается от ожидаемого 31.1797 примерно на 0.8203.
    # Это больше допустимой разницы примерно 0.0312 (0,1% от 31.1797).
    


def test_rm_prediction():
    """Проверяет прогноз при изменении RM."""
    result = predict(7.575, 4.98, 15.3, 296)
    assert result == pytest.approx(35.670964639576994, rel=1e-3)


def test_lstat_prediction():
    """Проверяет прогноз при изменении LSTAT."""
    result = predict(6.575, 14.98, 15.3, 296)
    assert result == pytest.approx(25.22484611366127, rel=1e-3)


def test_ptratio_prediction():
    """Проверяет прогноз при изменении PTRATIO."""
    result = predict(6.575, 4.98, 18.3, 296)
    assert result == pytest.approx(28.674955143968848, rel=1e-3)


def test_tax_prediction():
    """Проверяет прогноз при изменении TAX."""
    result = predict(6.575, 4.98, 15.3, 306)
    assert result == pytest.approx(31.16833075958937, rel=1e-3)


def test_empty_input():
    """Проверяет пустое значение."""
    with pytest.raises(ValueError):
        make_input(None, 4.98, 15.3, 296)


def test_out_of_range():
    """Проверяет значение за пределами диапазона."""
    with pytest.raises(ValueError):
        make_input(16, 4.98, 15.3, 296)


def test_equation():
    """Проверяет формулу и коэффициенты."""
    equation = get_equation()
    assert equation.startswith("$$")
    assert r"+ 4.49 \cdot \mathrm{RM}" in equation
    assert r"- 0.60 \cdot \mathrm{LSTAT}" in equation
    assert r"- 0.83 \cdot \mathrm{PTRATIO}" in equation
    assert r"- 0.00 \cdot \mathrm{TAX}" in equation


def test_r2():
    """Проверяет R² на тестовой выборке."""
    _, r2_test = get_r2()
    assert r2_test == pytest.approx(0.653086, rel=1e-3)
