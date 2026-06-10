#!/usr/bin/env python3
"""list_tasks.py — разделяет задачи на shopping (storefront) и shopping_admin (CMS).
admin-задачи работают на нашем образе, storefront — требуют каталог с ценами."""
import sys
sys.path.insert(0, "/workspace")

from collections import Counter
import browsergym.webarena as wa
from browsergym.webarena.task import GenericWebArenaTask

admin_tasks, shop_tasks = [], []

for tid in wa.ALL_WEBARENA_TASK_IDS[:812]:
    num = int(str(tid).split(".")[-1])
    try:
        t = GenericWebArenaTask(task_id=num, seed=42)
        cfg = t.task_configs[0] if t.task_configs else {}
        sites = cfg.get("sites", [])
        intent = cfg.get("intent", "")
        if "shopping_admin" in sites:
            admin_tasks.append((str(tid), intent))
        elif "shopping" in sites:
            shop_tasks.append((str(tid), intent))
    except Exception:
        continue

print(f"\n=== shopping_admin (CMS, РАБОТАЕТ у нас): {len(admin_tasks)} ===")
for tid, intent in admin_tasks[:30]:
    print(f"  {tid}: {intent[:70]}")

print(f"\n=== shopping (storefront, нужен каталог): {len(shop_tasks)} ===")
for tid, intent in shop_tasks[:10]:
    print(f"  {tid}: {intent[:70]}")

# ID admin-задач для сбора
admin_ids = ",".join(t.split(".")[-1] for t, _ in admin_tasks[:30])
print(f"\n=== admin task IDs (для --task_ids) ===")
print(admin_ids)
