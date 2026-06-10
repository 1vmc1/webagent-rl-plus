#!/usr/bin/env python3
"""debug_episode.py — детальная диагностика эпизода."""
import sys
sys.path.insert(0, "/workspace")

import gymnasium as gym
import browsergym.webarena
from webagent_rl_plus.env.webarena_env import extract_bg_elements

wa = browsergym.webarena
tid = wa.ALL_WEBARENA_TASK_IDS[0]
gym_id = f"browsergym/{tid}"
print(f"=== Task: {tid} | gym_id: {gym_id} ===")

env = gym.make(gym_id, headless=True, timeout=30000)
obs, info = env.reset(seed=42)

goal = obs.get("goal", info.get("goal", "?"))
print(f"Goal: {goal}")
print(f"Info keys: {list(info.keys())}")

elems = extract_bg_elements(obs)
print(f"\nElements: {len(elems)}")

# Найдём кликабельные элементы
clickable = [e for e in elems if e["clickable"]]
print(f"Clickable: {len(clickable)}")
for e in clickable[:3]:
    print(f"  {e['text']}")

actions = [
    'noop()',
    f'click("{clickable[0]["bid"]}")' if clickable else 'noop()',
    f'click("{clickable[1]["bid"]}")' if len(clickable) > 1 else 'noop()',
]

for i, action in enumerate(actions):
    print(f"\n--- Step {i}: {action} ---")
    try:
        next_obs, r, term, trunc, si = env.step(action)
        print(f"  reward={r}, terminated={term}, truncated={trunc}")
        task_info = si.get("task_info", {})
        print(f"  task_info keys: {list(task_info.keys())}")
        for k, v in task_info.items():
            print(f"    {k}: {v}")
        if term or trunc:
            print(f"  >>> EPISODE ENDED at step {i}")
            break
        obs = next_obs
        elems = extract_bg_elements(obs)
        print(f"  Elements after step: {len(elems)}")
    except Exception as e:
        print(f"  FAILED: {e}")
        break

env.close()
print("\nDone")
