#!/usr/bin/env bash
set -e

echo "══════════════════════════════════════════════════════"
echo "  WebAgent-RL+ | WebArena Container"
echo "══════════════════════════════════════════════════════"

# ── Xvfb ──────────────────────────────────────────────────
if ! pgrep -x Xvfb > /dev/null; then
    Xvfb :99 -screen 0 1280x720x24 -ac &
    sleep 1
    echo "[init] Xvfb started on :99"
fi
export DISPLAY=:99

# ── VNC (опционально) ─────────────────────────────────────
if [ "${ENABLE_VNC:-false}" = "true" ]; then
    x11vnc -display :99 -forever -nopw -shared -rfbport 5900 &
    websockify --web /usr/share/novnc/ 6080 localhost:5900 &
    echo "[init] VNC on :5900, noVNC on :6080"
fi

# ── __init__.py ───────────────────────────────────────────
REPO=/workspace/webagent_rl_plus
for d in "$REPO" "$REPO/executor" "$REPO/planner" "$REPO/reward" \
         "$REPO/curriculum" "$REPO/env" "$REPO/utils"; do
    if [ -d "$d" ] && [ ! -f "$d/__init__.py" ]; then
        touch "$d/__init__.py"
        echo "[init] Created $d/__init__.py"
    fi
done

# ── Проверка ──────────────────────────────────────────────
python3 -c "
from webagent_rl_plus.executor.policy import ExecutorPolicy
print('[init] ✓ Core imports OK')
" 2>&1 || echo "[init] ⚠ Import check failed"

python3 -c "
import torch
if torch.cuda.is_available():
    print(f'[init] ✓ GPU: {torch.cuda.get_device_name(0)}')
else:
    print('[init] ✗ No GPU')
"

echo "══════════════════════════════════════════════════════"
echo "[init] Executing: $@"
echo "══════════════════════════════════════════════════════"

exec "$@"
