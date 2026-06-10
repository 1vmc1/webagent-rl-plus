# webarena/Dockerfile
# Базовый образ с CUDA 12.8 — поддерживает Blackwell (sm_120)
FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ── Azure-зеркало ────────────────────────────────────────────
RUN sed -i 's|http://archive.ubuntu.com/ubuntu|http://azure.archive.ubuntu.com/ubuntu|g' /etc/apt/sources.list \
    && sed -i 's|http://security.ubuntu.com/ubuntu|http://azure.archive.ubuntu.com/ubuntu|g' /etc/apt/sources.list

# ── Системные зависимости ─────────────────────────────────────
RUN apt-get update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
       python3-pip python3-dev \
       git curl wget unzip xvfb \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python 2>/dev/null || true

WORKDIR /workspace

# ── PyTorch cu128 (стабильный → nightly fallback) ────────────
RUN pip install --no-cache-dir \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 \
    || pip install --no-cache-dir --pre \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# Проверка: должен видеть sm_120 в списке архитектур
RUN python -c "import torch; print(f'PyTorch {torch.__version__}'); archs = torch.cuda.get_arch_list(); print(f'CUDA archs: {archs}'); assert any('12' in a for a in archs), f'sm_120 NOT in {archs}'" \
    || echo "WARNING: sm_120 not in arch list, GPU kernels may fail"

# ── Python зависимости ────────────────────────────────────────
COPY webarena/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# ── BrowserGym (тянет свою версию playwright) ─────────────────
RUN pip install --no-cache-dir "browsergym[webarena]>=0.13.0"

# ── Chromium ПОСЛЕ browsergym (он может обновить playwright) ──
RUN python -m playwright install --with-deps chromium

# ── Entrypoint ────────────────────────────────────────────────
COPY webarena/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENV PYTHONPATH=/workspace
ENV DISPLAY=:99

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
