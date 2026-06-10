# docker/miniwob_server/Dockerfile
# Лёгкий nginx-сервер с HTML-файлами MiniWob++
FROM python:3.11-slim

WORKDIR /app

# Скачиваем MiniWob++ HTML-файлы
RUN apt-get update && apt-get install -y git && \
    git clone --depth=1 https://github.com/Farama-Foundation/miniwob-plusplus.git /miniwob && \
    apt-get remove -y git && apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/*

# Запускаем встроенный HTTP-сервер Python
EXPOSE 8080

CMD ["python", "-m", "http.server", "8080", "--directory", "/miniwob"]
