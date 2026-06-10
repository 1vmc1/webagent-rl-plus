FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime
WORKDIR /workspace

RUN DEBIAN_FRONTEND=noninteractive apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y \
    wget curl git gcc \
    libglib2.0-0 libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 \
    libcups2 libdrm2 libdbus-1-3 libxcb1 libxkbcommon0 libx11-6 \
    libxcomposite1 libxdamage1 libxext6 libxfixes3 libxrandr2 \
    libgbm1 libpango-1.0-0 libcairo2 libasound2 \
    fonts-liberation libappindicator3-1 xdg-utils \
    xvfb x11vnc novnc websockify \
    && rm -rf /var/lib/apt/lists/*

COPY requirements_docker.txt .
RUN pip install --no-cache-dir -r requirements_docker.txt

RUN playwright install chromium
RUN playwright install-deps chromium

COPY . /workspace/webagent_rl_plus
WORKDIR /workspace/webagent_rl_plus
RUN pip install -e . --no-deps || true

ENV MINIWOB_URL="http://miniwob-server:8080/miniwob/html/miniwob/"
ENV PYTHONPATH="/workspace"
ENV DISPLAY=":99"

COPY docker/agent/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]

# Запуск Xvfb + x11vnc + noVNC + обучение
CMD ["bash", "-c", "\
    Xvfb :99 -screen 0 1280x1024x24 -ac & \
    sleep 1 && \
    x11vnc -display :99 -nopw -listen 0.0.0.0 -xkb -forever -shared & \
    websockify --web=/usr/share/novnc 6080 localhost:5900 & \
    sleep 1 && \
    python train_miniwob.py ppo.total_env_steps=50000"]
