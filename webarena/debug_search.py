#!/usr/bin/env python3
"""debug_search.py — кликаем в товар, проверяем видна ли цена на его странице.
Также пробуем сортировку по цене (Sort By Price) для price-range задач."""
import sys
sys.path.insert(0, "/workspace")

import gymnasium as gym
import browsergym.webarena
from webagent_rl_plus.env.webarena_env import extract_bg_elements

def find_prices(elems):
    return [e for e in elems if "$" in e["name"]]

env = gym.make("browsergym/webarena.124", headless=True, timeout=30000)
obs, info = env.reset(seed=42)
print(f"TASK: {obs.get('goal','?')}\n")

elems = extract_bg_elements(obs, 100)
search_bid = next((e["bid"] for e in elems if e["role"]=="combobox" and "search" in e["name"].lower()), None)

# Поиск
env.step(f'fill("{search_bid}", "earphone")')
obs, r, term, trunc, info = env.step(f'press("{search_bid}", "Enter")')
print(f"After search URL: {obs.get('url','?')}")
elems = extract_bg_elements(obs, 150)
prices = find_prices(elems)
print(f"Prices on results page: {len(prices)}")
for p in prices[:5]:
    print(f"  {p['text'][:60]}")

# Находим первый товар-ссылку (не навигацию)
NAV = {"privacy and cookie policy","advanced search","search terms","contact us",
       "about us","customer service","store logo","skip to content","home"}
product = None
for e in elems:
    if e["role"]=="link" and len(e["name"])>18 and e["name"].lower().strip() not in NAV:
        if "set ascending" not in e["name"].lower():
            product = e
            break

if product:
    print(f"\n>>> Clicking product: {product['text'][:50]}")
    pbid = product["bid"]
    obs, r, term, trunc, info = env.step(f'click("{pbid}")')
    print(f"  URL: {obs.get('url','?')}")
    elems = extract_bg_elements(obs, 150)
    prices = find_prices(elems)
    print(f"\n=== PRICES on product page: {len(prices)} ===")
    for p in prices[:10]:
        print(f"  {p['text'][:60]}")
    # Заголовок товара
    for e in elems[:15]:
        if e["role"] in ("heading","StaticText") and len(e["name"])>5:
            print(f"  info: {e['text'][:60]}")

env.close()
print("\nDone")
