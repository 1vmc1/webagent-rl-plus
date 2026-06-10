FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

WORKDIR /workspace

RUN apt-get update && apt-get install -y \
    xvfb x11vnc websockify novnc \
    && rm -rf /var/lib/apt/lists/*

# Копируем из оригинального образа
COPY --from=1vmc1/webagent_rl_plus-agent:latest /workspace/webagent_rl_plus /workspace/webagent_rl_plus
COPY --from=1vmc1/webagent_rl_plus-agent:latest /entrypoint.sh /entrypoint.sh

# Пинаем версии явно — torch уже в базовом образе 2.1.2+cu121
RUN pip install --no-cache-dir \
    browsergym[miniwob]==0.14.3 \
    transformers==4.44.0 \
    accelerate==0.34.0 \
    bitsandbytes==0.43.3 \
    hydra-core \
    omegaconf \
    gymnasium

WORKDIR /workspace/webagent_rl_plus
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]