# доп: Docker — запуск приложения Gradio в контейнере

FROM python:3.11-slim

WORKDIR /app

# Установка необходимых библиотек
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копирование программы, данных и обученной модели
COPY . .

# Настройки Gradio
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

EXPOSE 7860

# Запуск приложения
CMD ["python", "app.py"]