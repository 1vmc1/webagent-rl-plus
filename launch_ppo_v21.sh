#!/bin/bash
# launch_ppo_v21.sh — Запуск PPO v21 через Docker
# Запускать из корня проекта на хосте
set -euo pipefail

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║         WebAgent-RL+ PPO v21 — Docker Launch               ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# ── Проверка файлов на хосте ─────────────────────────────────────────────
echo "Файлы:"
FAIL=0
for f in train_miniwob_v21.py config/multirun_v21.yaml outputs/sft_v5.pt; do
    if [ -f "$f" ]; then echo "  ✓ $f"
    else echo "  ✗ $f"; FAIL=1; fi
done

if grep -q "def train.*mode.*bool" webagent_rl_plus/executor/policy.py 2>/dev/null; then
    echo "  ✓ policy.py (v21)"
elif [ -f "policy_v21.py" ]; then
    cp policy_v21.py webagent_rl_plus/executor/policy.py
    echo "  ✓ policy.py ← скопирован из policy_v21.py"
else
    echo "  ✗ policy.py без v21 override"; FAIL=1
fi

[ "$FAIL" -eq 1 ] && { echo ""; echo "Файлы не на месте."; exit 1; }
echo ""

# ── Запуск ────────────────────────────────────────────────────────────────
LOGFILE="outputs/ppo_v21_$(date +%Y%m%d_%H%M%S).log"
echo "Лог: $LOGFILE"
echo ""

docker compose run --rm agent bash -c "\
    echo '── GPU ──' && \
    python3 -c \"import torch; print(torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_mem/1e9:.1f}GB')\" && \
    echo '' && \
    echo '── SFT checkpoint ──' && \
    python3 -c \"
import torch
s = torch.load('outputs/sft_v5.pt', map_location='cpu')
if isinstance(s, dict) and 'policy_state_dict' in s: s = s['policy_state_dict']
print(f'  {len(s)} keys, {sum(v.numel() for v in s.values()):,} params')
\" && \
    echo '' && \
    echo '── Запуск PPO v21 ──' && \
    python3 train_miniwob_v21.py \
        --config-path config \
        --config-name multirun_v21 \
        sft_checkpoint=outputs/sft_v5.pt \
" 2>&1 | tee "$LOGFILE"
