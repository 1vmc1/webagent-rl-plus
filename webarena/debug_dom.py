#!/usr/bin/env python3
"""debug_dom.py — что реально в axtree: какие роли, есть ли StaticText с ценами."""
import sys
sys.path.insert(0, "/workspace")

from collections import Counter
import gymnasium as gym
import browsergym.webarena

# Задача с поиском товара
env = gym.make("browsergym/webarena.124", headless=True, timeout=30000)
obs, info = env.reset(seed=42)
print(f"TASK: {obs.get('goal','?')}\n")

# Сделаем поиск чтобы попасть на страницу с товарами
nodes = obs.get("axtree_object", {}).get("nodes", [])
print(f"Total axtree nodes: {len(nodes)}\n")

# Считаем роли
role_counter = Counter()
text_samples = []
for node in nodes:
    role_obj = node.get("role", {})
    role = role_obj.get("value","?") if isinstance(role_obj,dict) else str(role_obj)
    role_counter[role] += 1
    name_obj = node.get("name", {})
    name = name_obj.get("value","") if isinstance(name_obj,dict) else str(name_obj)
    # Собираем образцы текста (StaticText, цены)
    if role in ("StaticText", "text", "generic") and name.strip():
        if "$" in name or any(c.isdigit() for c in name):
            text_samples.append(f"  [{role}] {name[:60]}")

print("=== ROLES on dashboard ===")
for role, cnt in role_counter.most_common(20):
    print(f"  {role:25s}: {cnt}")

print(f"\n=== Text/price samples ({len(text_samples)}) ===")
for s in text_samples[:20]:
    print(s)

env.close()
print("\nDone")
