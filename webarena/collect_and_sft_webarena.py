#!/usr/bin/env python3
"""collect_and_sft_webarena.py — SFT для WebArena.

Этап 3 плана: собрать демонстрации через Qwen3 (thinking ON), обучить
политику с расширенным action space (7 действий), затем RL поверх SFT.

Отличия от MiniWob collect_and_sft.py:
  - НЕТ hardcoded стратегий (задачи WebArena слишком разнообразны)
  - Только LLM-guided сбор: Qwen3 решает что делать на каждом шаге
  - 7-action space: click/type/scroll/select/goto/go_back/stop
  - Демонстрации помечаются успехом WebArena evaluator

Usage:
  # Сбор демонстраций (медленно — Qwen3 на каждом шаге)
  python collect_and_sft_webarena.py --phase collect \\
      --n_episodes 3 --model /models/Qwen3-8B --demos_path outputs/wa_demos.json

  # Обучение SFT на собранных демо
  python collect_and_sft_webarena.py --phase sft \\
      --demos_path outputs/wa_demos.json --epochs 20 \\
      --out outputs/sft_webarena.pt

  # Оба этапа
  python collect_and_sft_webarena.py --phase both --n_episodes 3 --epochs 20
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

# sys.path → /workspace (для webagent_rl_plus.*)
_WEBARENA_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_WEBARENA_DIR)
_WORKSPACE = os.path.dirname(_REPO_ROOT)
if _WORKSPACE not in sys.path:
    sys.path.insert(0, _WORKSPACE)

import numpy as np
import torch
import torch.nn.functional as F

from webagent_rl_plus.env.browser_env import (
    ACTION_CLICK, ACTION_TYPE, ACTION_SCROLL, ACTION_SELECT,
    ACTION_GOTO, ACTION_GO_BACK, ACTION_STOP,
    ACTION_NAMES, N_ACTION_TYPES_WEBARENA,
    TEXT_INPUT_ROLES,
)

N_ACTIONS = N_ACTION_TYPES_WEBARENA  # 7


# ═══════════════════════════════════════════════════════════════
# PART 1: LLM-GUIDED DEMO COLLECTION
# ═══════════════════════════════════════════════════════════════

# Промпт для Qwen3 — решает следующее действие в формате WebArena.
SYSTEM_PROMPT = """You are an expert web navigation agent. Given a task and the current page's accessibility tree, decide the SINGLE next action.

Available actions:
- click(bid): click element with given bid
- type(bid, text): type text into a field. For search boxes, this automatically submits (presses Enter).
- select(bid, value): select dropdown option
- goto(url): navigate to a URL
- go_back(): browser back button
- stop(answer): finish task. For info-seeking tasks put the CONCRETE answer (e.g. a price range "$10.00 to $50.00"); for action tasks put "done"; if truly impossible put "N/A".

IMPORTANT rules:
- The accessibility tree shows BOTH interactive elements (links, buttons, inputs) AND text content (prices like "$17.60", counts, names, headings). Read the text content to find answers.
- For invoice/order tasks: navigate Sales > Invoices (or Orders), find the EXACT invoice number mentioned in the task (e.g. "000000001"), open it, then read its Grand Total.
- For review-count tasks: navigate to Reports or Marketing > Reviews, read the exact count shown.
- For "which customer" tasks: navigate Reports > Customers (e.g. Order Count), the answer may be MULTIPLE names — include all of them.
- Do NOT answer from the first page. NAVIGATE to the specific data, READ the exact value, THEN stop.
- Only use stop() when the concrete answer value is visible in the current page text.

Think step by step, then output EXACTLY one JSON object on the final line:
{"action":"<click|type|select|goto|go_back|stop>","bid":"<element bid or empty>","text":"<text/url/answer or empty>"}"""

USER_TEMPLATE = """Task: {task}

Current URL: {url}

Accessibility tree (interactive elements):
{dom}

Previous actions:
{history}

What is the next action?"""


def _extract_elements(obs, max_elements=64):
    """Извлечение DOM — переиспользуем единую логику из webarena_env
    (включает StaticText/цены/контент, не только кликабельные)."""
    from webagent_rl_plus.env.webarena_env import extract_bg_elements
    return extract_bg_elements(obs, max_elements=max_elements)


def _parse_llm_action(text):
    """Парсит JSON-действие из ответа Qwen3. Устойчив к <think>, ```json, переносам."""
    # 1. Убираем thinking-блок
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif "<think>" in text:
        # Thinking не закрылся (оборвался по лимиту токенов) — JSON не будет
        return None
    # 2. Убираем markdown code fences
    text = text.replace("```json", "").replace("```", "")

    # 3. Пробуем найти все сбалансированные {...} блоки (с поддержкой вложенности)
    candidates = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append(text[start:i+1])
                start = -1

    # 4. Берём последний кандидат, содержащий "action"
    for cand in reversed(candidates):
        if '"action"' not in cand and "'action'" not in cand:
            continue
        # Нормализуем одинарные кавычки → двойные
        normalized = cand.replace("'", '"')
        try:
            data = json.loads(normalized)
        except json.JSONDecodeError:
            # Последняя попытка: вытащить поля регексами
            data = _regex_extract_fields(cand)
            if data is None:
                continue
        action = str(data.get("action", "")).lower().strip()
        if not action:
            continue
        return {
            "action": action,
            "bid": str(data.get("bid", "")).strip(),
            "text": str(data.get("text", "")).strip(),
        }
    return None


def _regex_extract_fields(s):
    """Fallback: вытаскивает action/bid/text регексами если JSON битый."""
    a = re.search(r'"?action"?\s*:\s*"?([a-z_]+)"?', s, re.IGNORECASE)
    if not a:
        return None
    b = re.search(r'"?bid"?\s*:\s*"?([^",}\s]+)"?', s)
    t = re.search(r'"?text"?\s*:\s*"([^"]*)"', s)
    return {
        "action": a.group(1),
        "bid": b.group(1) if b else "",
        "text": t.group(1) if t else "",
    }


def _action_to_browsergym(parsed, elements):
    """LLM action dict → список BrowserGym команд + (action_type, element_idx, fill_text).

    Возвращает (bg_actions: list[str], action_type, element_idx, fill_text).
    Для type в search-поле возвращает [fill, press Enter] — поиск без Enter
    не субмитится (по офиц. документации fill не нажимает Enter)."""
    action = parsed["action"]
    bid = parsed["bid"]
    text = parsed["text"]

    elem_idx = 0
    role = ""
    for i, el in enumerate(elements):
        if el["bid"] == bid:
            elem_idx = i
            role = el.get("role", "")
            break

    if action == "click":
        return [f'click("{bid}")'], ACTION_CLICK, elem_idx, ""
    elif action == "type":
        t = text.replace('"', '\\"')
        cmds = [f'fill("{bid}", "{t}")']
        # search-поля: добавляем Enter для submit (офиц. API: fill не субмитит)
        if role in ("searchbox", "textbox", "combobox"):
            cmds.append(f'press("{bid}", "Enter")')
        return cmds, ACTION_TYPE, elem_idx, text
    elif action == "select":
        t = text.replace('"', '\\"')
        return [f'select_option("{bid}", "{t}")'], ACTION_SELECT, elem_idx, text
    elif action == "goto":
        return [f'goto("{text}")'], ACTION_GOTO, 0, text
    elif action == "go_back":
        return ["go_back()"], ACTION_GO_BACK, 0, ""
    elif action == "stop":
        t = text.replace('"', '\\"')
        return [f'send_msg_to_user("{t}")'], ACTION_STOP, 0, text
    else:
        return ["noop()"], ACTION_CLICK, elem_idx, ""


def collect_demos(args):
    import gymnasium as gym
    try:
        import browsergym.webarena  # noqa
    except ImportError:
        print("ERROR: browsergym.webarena not available")
        return

    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from webagent_rl_plus.env.webarena_env import build_webarena_task_pool

    print(f"=== COLLECTING WebArena DEMOS via {args.model} ===")

    # Загружаем Qwen3 с thinking
    print(f"Loading {args.model} (4-bit)...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map="cuda:0",
        attn_implementation="eager", trust_remote_code=True,
    )
    model.eval()
    print("Model loaded.")

    # Пул задач (shopping/cms only)
    task_pool = build_webarena_task_pool(
        max_tasks=812, allowed_sites={"shopping", "shopping_admin"},
    )
    print(f"Task pool: {len(task_pool)} tasks")

    # Загружаем существующие демо для накопления
    existing = []
    if os.path.exists(args.demos_path):
        with open(args.demos_path) as f:
            existing = json.load(f).get("demos", [])
        print(f"Loaded {len(existing)} existing demos")

    demos = []
    n_success = 0
    max_steps = args.max_steps
    timeout_ms = 30000

    # Ограничиваем число задач для сбора
    if args.task_ids:
        wanted = set(args.task_ids.split(","))
        tasks_to_run = [t for t in task_pool
                        if t.task_id.split(".")[-1] in wanted or t.task_id in wanted]
        print(f"Filtered to {len(tasks_to_run)} tasks by --task_ids")
    else:
        tasks_to_run = task_pool[:args.n_tasks] if args.n_tasks else task_pool

    for ti, task in enumerate(tasks_to_run):
        gym_id = task.metadata.get("gym_id", f"browsergym/webarena.{task.task_id}")

        for ep in range(args.n_episodes):
            seed = 42 + ep
            try:
                env = gym.make(gym_id, headless=True, timeout=timeout_ms)
                obs, info = env.reset(seed=seed)
            except Exception as e:
                print(f"  [{task.task_id}] reset failed: {e}")
                continue

            task_desc = obs.get("goal", info.get("goal", task.description))
            url = obs.get("url", "")
            history = []
            transitions = []
            success = False
            n_parse_fails = 0

            for step in range(max_steps):
                elements = _extract_elements(obs, max_elements=80)
                dom_str = "\n".join(el["text"] for el in elements[:60]) or "[empty]"
                hist_str = "\n".join(history[-5:]) or "(none)"

                user_msg = USER_TEMPLATE.format(
                    task=task_desc, url=url, dom=dom_str, history=hist_str,
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ]

                try:
                    inputs = tok.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True,
                        return_tensors="pt", enable_thinking=True,
                    ).to(model.device)
                except TypeError:
                    inputs = tok.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True,
                        return_tensors="pt",
                    ).to(model.device)

                with torch.no_grad():
                    out_ids = model.generate(
                        inputs, max_new_tokens=2048, do_sample=True,
                        temperature=0.3, top_p=0.9,
                        pad_token_id=tok.eos_token_id,
                    )
                gen = tok.decode(out_ids[0][inputs.shape[1]:], skip_special_tokens=True)

                parsed = _parse_llm_action(gen)
                if parsed is None:
                    if step == 0 and ep == 0:
                        print(f"    [parse fail] raw: {gen[:200]!r}", flush=True)
                    n_parse_fails += 1
                    if n_parse_fails > 3:
                        break
                    continue

                bg_actions, atype, eidx, fill_text = _action_to_browsergym(parsed, elements)
                dom_texts = [el["text"] for el in elements[:32]] or ["[empty page]"]

                # Строка для логов/истории (объединяем мультикоманды)
                bg_action_str = " ; ".join(bg_actions)

                if args.verbose:
                    print(f"      step{step}: {bg_action_str[:70]}", flush=True)

                # Детектор зацикливания
                if len(history) >= 2 and bg_action_str[:80] == history[-1] == history[-2]:
                    if args.verbose:
                        print(f"      [loop detected, breaking]", flush=True)
                    break

                # Записываем transition ДО шага (для SFT)
                transitions.append({
                    "dom_texts": dom_texts,
                    "subgoal_text": task_desc[:200],
                    "action_type": atype,
                    "element_idx": min(eidx, 31),
                    "fill_text": fill_text,
                })

                history.append(bg_action_str[:80])

                # stop — завершаем эпизод
                if atype == ACTION_STOP:
                    try:
                        nobs, r, term, trunc, sinfo = env.step(bg_actions[0])
                        ti_info = sinfo.get("task_info", {})
                        # WebArena возвращает успех через reward (1.0) ИЛИ task_info
                        success = bool(
                            r >= 1.0
                            or ti_info.get("success", False)
                            or (ti_info.get("DONE_GLOBAL") and ti_info.get("REWARD_GLOBAL", 0) > 0)
                        )
                        if args.verbose:
                            print(f"      [stop] reward={r}, success={success}, "
                                  f"task_info={ti_info}", flush=True)
                    except Exception as e:
                        if args.verbose:
                            print(f"      [stop error] {e}", flush=True)
                    break

                # Исполняем все команды действия (fill, потом Enter) последовательно
                step_failed = False
                for cmd in bg_actions:
                    try:
                        nobs, r, term, trunc, sinfo = env.step(cmd)
                    except Exception:
                        step_failed = True
                        break
                    ti_info = sinfo.get("task_info", {})
                    if ti_info.get("success") or (ti_info.get("DONE_GLOBAL") and ti_info.get("REWARD_GLOBAL", 0) > 0):
                        success = True
                        break
                    if term or trunc:
                        break
                if step_failed:
                    break

                obs = nobs
                url = obs.get("url", url)

            env.close()

            status = "✓" if success else "✗"
            print(f"  [{ti+1}/{len(tasks_to_run)}] {task.task_id} ep{ep}: "
                  f"{status} {len(transitions)} steps")

            if success and transitions:
                demos.append({
                    "task_id": task.task_id,
                    "task_desc": task_desc,
                    "site": task.metadata.get("site", "unknown"),
                    "n_steps": len(transitions),
                    "transitions": transitions,
                    "success": True,
                })
                n_success += 1

        # Инкрементальное сохранение
        all_demos = existing + demos
        os.makedirs(os.path.dirname(args.demos_path) or ".", exist_ok=True)
        with open(args.demos_path, "w") as f:
            json.dump({"demos": all_demos, "stats": {"success": n_success}}, f, indent=2)

    print(f"\n=== Collected {n_success} successful demos "
          f"({len(existing) + len(demos)} total) → {args.demos_path} ===")


# ═══════════════════════════════════════════════════════════════
# PART 2: SFT TRAINING (7-action policy)
# ═══════════════════════════════════════════════════════════════

def sft_train(args):
    from webagent_rl_plus.executor.policy import ExecutorPolicy

    print(f"=== SFT TRAINING (WebArena, 7 actions) ===")
    with open(args.demos_path) as f:
        demos = json.load(f)["demos"]
    print(f"Loaded {len(demos)} demos")

    if len(demos) < 3:
        print("Not enough demos. Collect more first.")
        return

    # Извлекаем transitions с весом по длине эпизода
    transitions = []
    for demo in demos:
        n = max(1, demo["n_steps"])
        w = 1.0 / n
        for t in demo["transitions"]:
            t["sft_weight"] = w
            transitions.append(t)

    # Action distribution
    act_dist = Counter(t["action_type"] for t in transitions)
    print("Action distribution:")
    for at in sorted(act_dist):
        print(f"  {ACTION_NAMES.get(at, at)}: {act_dist[at]}")

    random.shuffle(transitions)
    val_size = max(8, len(transitions) // 10)
    val_set = transitions[:val_size]
    train_set = transitions[val_size:]
    print(f"Train: {len(train_set)}, Val: {len(val_set)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = ExecutorPolicy(
        hidden_dim=args.hidden_dim,
        n_action_types=N_ACTIONS,   # 7!
        encoder_mode="simple",
    ).to(device)

    n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Model: {n_params:,} params, n_actions={N_ACTIONS}")

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.sft_lr, weight_decay=0.01,
    )

    best_val = float("inf")
    patience, pc = 5, 0
    best_state = None

    for epoch in range(args.epochs):
        policy.train()
        random.shuffle(train_set)
        tl, tc, ec = 0.0, 0, 0

        for t in train_set:
            n_elems = len(t["dom_texts"])
            safe_elem = min(t["element_idx"], max(0, n_elems - 1))
            safe_act = min(t["action_type"], N_ACTIONS - 1)

            out = policy.forward(t["dom_texts"], t["subgoal_text"])
            type_logits = out["action_type_logits"].unsqueeze(0)
            elem_logits = out["element_logits"].unsqueeze(0)

            act_t = torch.tensor([safe_act], device=device)
            elem_t = torch.tensor([safe_elem], device=device)

            type_loss = F.cross_entropy(type_logits, act_t)
            # element loss только для действий с элементом (не goto/back/stop)
            if safe_act in (ACTION_CLICK, ACTION_TYPE, ACTION_SELECT) and elem_logits.shape[1] > safe_elem:
                elem_loss = F.cross_entropy(elem_logits, elem_t)
            else:
                elem_loss = torch.tensor(0.0, device=device)

            loss = (type_loss + elem_loss) * t.get("sft_weight", 1.0)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            tl += loss.item()
            if type_logits.argmax(-1).item() == safe_act:
                tc += 1
            if elem_logits.argmax(-1).item() == safe_elem:
                ec += 1

        # Validation
        policy.eval()
        vl = 0.0
        with torch.no_grad():
            for t in val_set:
                n_elems = len(t["dom_texts"])
                safe_elem = min(t["element_idx"], max(0, n_elems - 1))
                safe_act = min(t["action_type"], N_ACTIONS - 1)
                out = policy.forward(t["dom_texts"], t["subgoal_text"])
                type_logits = out["action_type_logits"].unsqueeze(0)
                act_t = torch.tensor([safe_act], device=device)
                vl += F.cross_entropy(type_logits, act_t).item()

        vl /= max(1, len(val_set))
        train_acc = tc / max(1, len(train_set)) * 100
        elem_acc = ec / max(1, len(train_set)) * 100
        print(f"Epoch {epoch+1}/{args.epochs}: train_loss={tl/len(train_set):.4f} "
              f"val_loss={vl:.4f} type_acc={train_acc:.1f}% elem_acc={elem_acc:.1f}%")

        if vl < best_val:
            best_val = vl
            best_state = {k: v.cpu().clone() for k, v in policy.state_dict().items()}
            pc = 0
        else:
            pc += 1
            if pc >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Сохраняем лучший чекпоинт
    if best_state:
        policy.load_state_dict(best_state)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({
        "policy_state_dict": policy.state_dict(),
        "n_action_types": N_ACTIONS,
        "hidden_dim": args.hidden_dim,
        "benchmark": "webarena",
        "best_val_loss": best_val,
    }, args.out)
    print(f"\n=== SFT done. Saved → {args.out} (val_loss={best_val:.4f}) ===")


# ═══════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["collect", "sft", "both"], default="both")
    p.add_argument("--model", default="/models/Qwen3-8B")
    p.add_argument("--demos_path", default="outputs/wa_demos.json")
    p.add_argument("--out", default="outputs/sft_webarena.pt")
    p.add_argument("--n_episodes", type=int, default=2, help="episodes per task")
    p.add_argument("--n_tasks", type=int, default=20, help="how many tasks to collect")
    p.add_argument("--max_steps", type=int, default=15)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--sft_lr", type=float, default=3e-4)
    p.add_argument("--verbose", action="store_true", help="print every step action")
    p.add_argument("--task_ids", type=str, default=None,
                   help="comma-separated task IDs to collect (e.g. 21,96,124)")
    args = p.parse_args()

    if args.phase in ("collect", "both"):
        collect_demos(args)
    if args.phase in ("sft", "both"):
        sft_train(args)


if __name__ == "__main__":
    main()
