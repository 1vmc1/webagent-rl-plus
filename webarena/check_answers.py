#!/usr/bin/env python3
"""check_answers.py — показывает эталонные ответы и eval-тип admin-задач."""
import sys
sys.path.insert(0, "/workspace")

import browsergym.webarena as wa
from browsergym.webarena.task import GenericWebArenaTask

for tid_num in [94, 95, 77, 78, 79, 64]:
    try:
        t = GenericWebArenaTask(task_id=tid_num, seed=42)
        cfg = t.task_configs[0] if t.task_configs else {}
        intent = cfg.get("intent", "")
        eval_cfg = cfg.get("eval", {})
        eval_types = eval_cfg.get("eval_types", [])
        ref = eval_cfg.get("reference_answers", {})
        print(f"\n=== webarena.{tid_num} ===")
        print(f"  intent: {intent}")
        print(f"  eval_types: {eval_types}")
        print(f"  reference_answers: {ref}")
        if "reference_answer_raw_annotation" in eval_cfg:
            print(f"  raw: {eval_cfg['reference_answer_raw_annotation']}")
    except Exception as e:
        print(f"  ERROR {tid_num}: {e}")
