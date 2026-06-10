#!/usr/bin/env python3
"""collect_and_sft.py v4 — Aligned tasks + 16 hardcoded strategies.

v4 changes:
  - ALIGNED 28 tasks with train_miniwob.py v18 (was mismatched!)
  - Added hardcoded strategies for: click-tab, click-checkboxes, enter-text,
    focus-text, click-dialog, click-widget, click-collapsible, navigate-tree,
    click-dialog-2, focus-text-2, click-color, click-link, use-spinner
  - Total hardcoded: 19 tasks (was 6)
  - Increased n_episodes for medium/hard tasks

Usage:
    python collect_and_sft.py --phase both --n_episodes 50 --epochs 8
"""

import argparse, json, os, random, re, time
from pathlib import Path
import numpy as np
import torch

# ── v4: ALIGNED with train_miniwob.py v18 ────────────────────────────────────
TASKS_EASY = [
    "click-button", "click-dialog", "focus-text", "enter-text",
    "click-widget", "login-user", "click-button-sequence", "click-link",
]
TASKS_MEDIUM = [
    "click-tab", "click-tab-2", "click-checkboxes", "click-color",
    "navigate-tree", "click-option", "focus-text-2", "click-dialog-2",
    "click-collapsible", "use-spinner",
]
TASKS_HARD = [
    "click-checkboxes-soft", "enter-text-dynamic", "enter-date",
    "enter-time", "search-engine", "social-media", "email-inbox",
]
TASKS_VERY_HARD = [
    "buy-ticket", "book-flight", "choose-date",
]
ALL_TASKS = TASKS_EASY + TASKS_MEDIUM + TASKS_HARD + TASKS_VERY_HARD

# Tasks with hardcoded strategies (19 total)
HARDCODED_TASKS = {
    # From v3:
    "click-option", "click-button-sequence", "login-user",
    "search-engine", "enter-date", "enter-time",
    # v4 new:
    "click-tab", "click-tab-2", "click-checkboxes", "click-checkboxes-soft",
    "enter-text", "enter-text-dynamic", "focus-text", "focus-text-2",
    "click-dialog", "click-dialog-2", "click-widget", "click-collapsible",
    "click-color", "click-link", "navigate-tree", "use-spinner",
}

ACTION_CLICK = 0; ACTION_TYPE = 1; ACTION_SCROLL = 2; ACTION_SELECT = 3


def collect_demos(args):
    import gymnasium as gym
    import browsergym.miniwob
    from webagent_rl_plus.planner.llm_planner import build_planner

    print(f"=== COLLECTING DEMOS v4: {args.n_episodes} eps/task, {len(ALL_TASKS)} tasks ===")
    print(f"Hardcoded strategies for: {len(HARDCODED_TASKS)} tasks")

    llm_config = {"model_name": args.model_name, "attn_implementation": "eager",
                  "max_new_tokens": 128, "prompt_cache_size": 64}
    planner = build_planner(llm_config, use_llm=True)

    demos, stats = [], {"total": 0, "success": 0, "by_task": {}}

    for task_name in ALL_TASKS:
        task_gym_id = f"browsergym/miniwob.{task_name}"
        if task_gym_id not in gym.envs.registry:
            print(f"\n--- {task_name} --- SKIPPED")
            stats["by_task"][task_name] = {"total": 0, "success": 0, "sr": 0}
            continue

        task_demos, task_success = [], 0
        # v4: more episodes for hard tasks
        if task_name in TASKS_VERY_HARD:
            n_eps = args.n_episodes * 3
        elif task_name in TASKS_HARD:
            n_eps = args.n_episodes * 2
        else:
            n_eps = args.n_episodes
        use_hc = task_name in HARDCODED_TASKS
        print(f"\n--- {task_name} ({n_eps} eps, {'HC' if use_hc else 'LLM'}) ---")

        for ep in range(n_eps):
            try:
                if use_hc:
                    result = _run_hardcoded(task_gym_id, task_name, args.headless, args.max_steps, ep)
                else:
                    result = _run_prompted(task_gym_id, planner, args.headless, args.max_steps, ep)
                stats["total"] += 1
                if result["success"]:
                    task_success += 1
                    task_demos.append(result)
                    if task_success <= 5:
                        tn = {0:"CLK",1:"TYP",2:"SCR",3:"SEL"}
                        acts = ",".join(tn.get(t["action_type"],"?") for t in result["transitions"])
                        print(f"  ep {ep}: SUCCESS ({result['n_steps']} steps, {acts})")
                elif ep < 3:
                    print(f"  ep {ep}: fail ({result['n_steps']} steps)")
            except Exception as e:
                if ep < 3: print(f"  ep {ep}: ERROR {e}")

        stats["success"] += task_success
        stats["by_task"][task_name] = {"total": n_eps, "success": task_success,
                                       "sr": task_success / max(1, n_eps) * 100}
        task_demos.sort(key=lambda d: d["n_steps"])
        demos.extend(task_demos)  # v4.1: take ALL successful demos, not just top 10
        print(f"  -> {task_name}: {task_success}/{n_eps} = {task_success/max(1,n_eps)*100:.0f}% (kept {min(len(task_demos),10)})")

    os.makedirs(os.path.dirname(args.demos_path) or ".", exist_ok=True)
    with open(args.demos_path, "w") as f:
        json.dump({"demos": demos, "stats": stats}, f, indent=2)

    ad = {}
    for d in demos:
        for t in d["transitions"]: ad[t["action_type"]] = ad.get(t["action_type"], 0) + 1
    tn = {0:"CLICK",1:"TYPE",2:"SCROLL",3:"SELECT"}
    print(f"\n=== DONE: {stats['success']}/{stats['total']} success ===")
    for at in sorted(ad): print(f"  {tn.get(at,at)}: {ad[at]}")
    print(f"\nPer-task SR:")
    for t,s in sorted(stats["by_task"].items(), key=lambda x:-x[1]["sr"]):
        print(f"  {t}: {s['sr']:.0f}% ({s['success']}/{s['total']})")
    return args.demos_path


# ═══ HARDCODED STRATEGIES ═══════════════════════════════════════════════════

def _run_hardcoded(task_gym_id, task_name, headless, max_steps, seed):
    import gymnasium as gym
    env = gym.make(task_gym_id, headless=headless)
    obs, info = env.reset(seed=seed)
    td = obs.get("goal", "")
    gf = _extract_goal_fields(td)

    fn = {
        # v3 strategies
        "click-option": _strat_click_option,
        "click-button-sequence": _strat_btn_seq,
        "login-user": _strat_login,
        "search-engine": _strat_search,
        "enter-date": _strat_date_time,
        "enter-time": _strat_date_time,
        # v4 NEW strategies
        "click-tab": _strat_click_target,
        "click-tab-2": _strat_click_target,
        "click-checkboxes": _strat_checkboxes,
        "click-checkboxes-soft": _strat_checkboxes,
        "enter-text": _strat_enter_text,
        "enter-text-dynamic": _strat_enter_text,
        "focus-text": _strat_focus_text,
        "focus-text-2": _strat_focus_text,
        "click-dialog": _strat_click_dialog,
        "click-dialog-2": _strat_click_dialog,
        "click-widget": _strat_click_target,
        "click-collapsible": _strat_click_collapsible,
        "click-color": _strat_click_color,
        "click-link": _strat_click_target,
        "navigate-tree": _strat_navigate_tree,
        "use-spinner": _strat_use_spinner,
    }.get(task_name, _strat_fallback)

    r = fn(env, obs, td, gf, max_steps)
    env.close()
    return r


def _do_step(env, action_str):
    """Execute action, return (obs, task_info, done)."""
    try:
        obs, _, term, trunc, info = env.step(action_str)
    except Exception:
        return None, {}, True
    ti = info.get("task_info", {})
    done = term or trunc or bool(ti.get("DONE_GLOBAL"))
    return obs, ti, done

def _check_success(ti):
    return bool(ti.get("DONE_GLOBAL") and ti.get("REWARD_GLOBAL", 0) > 0)

def _find_by_role(els, roles):
    for i,e in enumerate(els):
        if e["role"] in roles: return i
    return None

def _find_by_name_containing(els, text, roles=None):
    """Find element whose name contains text (case-insensitive)."""
    text_l = text.lower()
    for i, e in enumerate(els):
        if roles and e["role"] not in roles:
            continue
        if text_l in e["name"].lower():
            return i
    return None


# ── v3 strategies (unchanged) ─────────────────────────────────────────────────

def _strat_click_option(env, obs, td, gf, max_steps):
    """click-option: click select → wait → click option."""
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    for step in range(min(max_steps, 5)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        if step == 0:
            idx = _find_by_role(els, {"combobox","listbox"}) or _find_by_role(els, {"generic"}) or 0
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":f"Open dropdown for '{target}'","action_type":ACTION_CLICK,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if obs is None or _check_success(ti): success = _check_success(ti); break
            if done: break
        else:
            idx = None
            for i,e in enumerate(els):
                if e["role"] in ("option","menuitem","listitem") and target in e["name"].lower():
                    idx = i; break
            if idx is None:
                for i,e in enumerate(els):
                    if e["role"] in ("option","menuitem","listitem"): idx = i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":f"Select '{target}'","action_type":ACTION_SELECT,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if _check_success(ti): success = True
            if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_btn_seq(env, obs, td, gf, max_steps):
    """click-button-sequence: parse order, click in sequence."""
    trans, hist, success = [], [], False
    names = re.findall(r"button\s+(\w+)", td, re.I)
    if not names: names = re.findall(r"['\"]([^'\"]+)['\"]", td)

    for step in range(min(max_steps, len(names)+1)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        tgt = names[step].lower() if step < len(names) else ""
        idx = None
        for i,e in enumerate(els):
            if e["role"] == "button" and tgt in e["name"].lower(): idx = i; break
        if idx is None:
            for i,e in enumerate(els):
                if e["role"] == "button" and any(w in e["name"].lower() for w in tgt.split()): idx = i; break
        if idx is None: break
        bid = els[idx]["bid"]
        trans.append({"dom_texts":dt[:32],"subgoal_text":f"Click '{tgt}' ({step+1}/{len(names)})","action_type":ACTION_CLICK,"element_idx":idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_login(env, obs, td, gf, max_steps):
    """login-user: fill username, fill password, click submit."""
    trans, hist, success = [], [], False
    user = gf.get("username", gf.get("user", ""))
    pw = gf.get("password", gf.get("pass", ""))
    if not user:
        m = re.search(r"username\s*[:\s]*['\"]([^'\"]+)['\"]", td, re.I)
        if m: user = m.group(1)
    if not pw:
        m = re.search(r"password\s*[:\s]*['\"]([^'\"]+)['\"]", td, re.I)
        if m: pw = m.group(1)

    steps_todo = []
    if user: steps_todo.append(("username", user))
    if pw: steps_todo.append(("password", pw))
    steps_todo.append(("submit", ""))

    for si, (ft, fv) in enumerate(steps_todo):
        if si >= max_steps: break
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        if ft == "submit":
            idx = None
            for i,e in enumerate(els):
                if e["role"]=="button" and any(w in e["name"].lower() for w in ("submit","login","log in","sign")): idx=i; break
            if idx is None:
                for i,e in enumerate(els):
                    if e["role"]=="button": idx=i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":"Click submit","action_type":ACTION_CLICK,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
        else:
            idx = None
            for i,e in enumerate(els):
                if e["role"] in ("textbox","searchbox") and ft in e["name"].lower(): idx=i; break
            if idx is None:
                tbs = [(i,e) for i,e in enumerate(els) if e["role"] in ("textbox","searchbox")]
                if ft=="username" and len(tbs)>=1: idx=tbs[0][0]
                elif ft=="password" and len(tbs)>=2: idx=tbs[1][0]
                elif tbs: idx=tbs[0][0]
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":f"Fill {ft}","action_type":ACTION_TYPE,"element_idx":idx})
            hist.append(f'fill("{bid}", "{fv}")')
            obs, ti, done = _do_step(env, f'fill("{bid}", "{fv}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_search(env, obs, td, gf, max_steps):
    """search-engine: fill query, press Enter / click submit, click result."""
    trans, hist, success = [], [], False
    query = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: query = m.group(1)
    if not query: query = gf.get("text_0", "test")

    for step in range(min(max_steps, 4)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        if step == 0:
            idx = None
            for i,e in enumerate(els):
                if e["role"] in ("textbox","searchbox","combobox"): idx=i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":f"Search '{query}'","action_type":ACTION_TYPE,"element_idx":idx})
            hist.append(f'fill("{bid}", "{query}")')
            obs, ti, done = _do_step(env, f'fill("{bid}", "{query}")')
        elif step == 1:
            idx = None
            for i,e in enumerate(els):
                if e["role"]=="button" and any(w in e["name"].lower() for w in ("search","go","submit","find")): idx=i; break
            if idx is not None:
                bid = els[idx]["bid"]
                trans.append({"dom_texts":dt[:32],"subgoal_text":"Submit search","action_type":ACTION_CLICK,"element_idx":idx})
                hist.append(f'click("{bid}")')
                obs, ti, done = _do_step(env, f'click("{bid}")')
            else:
                trans.append({"dom_texts":dt[:32],"subgoal_text":"Submit search","action_type":ACTION_CLICK,"element_idx":0})
                hist.append('press("Enter")')
                obs, ti, done = _do_step(env, 'press("Enter")')
        else:
            idx = None
            for i,e in enumerate(els):
                if e["role"]=="link" and any(w.lower() in e["name"].lower() for w in query.split()): idx=i; break
            if idx is None:
                for i,e in enumerate(els):
                    if e["role"]=="link": idx=i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":f"Click result","action_type":ACTION_CLICK,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_date_time(env, obs, td, gf, max_steps):
    """enter-date/enter-time: fill input, click submit."""
    trans, hist, success = [], [], False
    val = ""
    m = re.search(r'(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})', td)
    if m: val = m.group(1)
    if not val:
        m = re.search(r'(\d{1,2}:\d{2}(?:\s*[AP]M)?)', td, re.I)
        if m: val = m.group(1)
    if not val:
        m = re.search(r"['\"]([^'\"]+)['\"]", td)
        if m: val = m.group(1)
    if not val: val = "01/01/2025"

    for step in range(min(max_steps, 3)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        if step == 0:
            idx = None
            for i,e in enumerate(els):
                if e["role"] in ("textbox","searchbox","spinbutton") or e.get("editable"): idx=i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":f"Enter {val}","action_type":ACTION_TYPE,"element_idx":idx})
            hist.append(f'fill("{bid}", "{val}")')
            obs, ti, done = _do_step(env, f'fill("{bid}", "{val}")')
        else:
            idx = None
            for i,e in enumerate(els):
                if e["role"]=="button" and any(w in e["name"].lower() for w in ("submit","ok","done","set")): idx=i; break
            if idx is None:
                for i,e in enumerate(els):
                    if e["role"]=="button": idx=i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":"Submit","action_type":ACTION_CLICK,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}


# ═══ v4 NEW STRATEGIES ════════════════════════════════════════════════════════

def _strat_click_target(env, obs, td, gf, max_steps):
    """Generic: find element matching target text in goal, click it.
    Works for click-tab, click-tab-2, click-widget, click-link."""
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    for step in range(min(max_steps, 3)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]

        # Find element by name match
        idx = None
        if target:
            for i, e in enumerate(els):
                if target in e["name"].lower():
                    idx = i; break
            # Fuzzy: any word match
            if idx is None:
                for i, e in enumerate(els):
                    if any(w in e["name"].lower() for w in target.split() if len(w) > 2):
                        idx = i; break
        if idx is None:
            # Fallback: first interactive element
            idx = _find_by_role(els, {"tab", "link", "button"}) or 0

        bid = els[idx]["bid"]
        at = ACTION_SELECT if els[idx]["role"] in ("tab", "option", "radio") else ACTION_CLICK
        trans.append({"dom_texts":dt[:32],"subgoal_text":f"Click '{target}'","action_type":at,"element_idx":idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_checkboxes(env, obs, td, gf, max_steps):
    """click-checkboxes / click-checkboxes-soft: check boxes matching target words."""
    trans, hist, success = [], [], False
    # Extract target words from goal
    targets = re.findall(r"['\"]([^'\"]+)['\"]", td)
    targets_lower = [t.lower() for t in targets]

    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]

    # Click each matching checkbox
    clicked = 0
    for target in targets_lower:
        for i, e in enumerate(els):
            if e["role"] in ("checkbox", "option") and target in e["name"].lower():
                bid = e["bid"]
                trans.append({"dom_texts":dt[:32],"subgoal_text":f"Check '{target}'","action_type":ACTION_SELECT,"element_idx":i})
                hist.append(f'click("{bid}")')
                obs, ti, done = _do_step(env, f'click("{bid}")')
                clicked += 1
                if obs is None or _check_success(ti) or done:
                    success = _check_success(ti) if ti else False
                    break
                els = _extract_bg_elements(obs)
                dt = [e["text"] for e in els]
                break
        if success: break

    # Try submit button if we checked some boxes
    if clicked > 0 and not success:
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        idx = None
        for i, e in enumerate(els):
            if e["role"] == "button" and any(w in e["name"].lower() for w in ("submit","ok","done")):
                idx = i; break
        if idx is None:
            for i, e in enumerate(els):
                if e["role"] == "button": idx = i; break
        if idx is not None:
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":"Submit","action_type":ACTION_CLICK,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if _check_success(ti): success = True

    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_enter_text(env, obs, td, gf, max_steps):
    """enter-text / enter-text-dynamic: fill textbox with target text, submit."""
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1)
    if not target:
        for k in sorted(gf.keys()):
            if k.startswith("text_"):
                target = gf[k]; break
    if not target:
        target = list(gf.values())[0] if gf else "test"

    for step in range(min(max_steps, 3)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        if step == 0:
            idx = None
            for i, e in enumerate(els):
                if e["role"] in ("textbox", "searchbox", "combobox") or e.get("editable"):
                    idx = i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":f"Enter '{target}'","action_type":ACTION_TYPE,"element_idx":idx})
            hist.append(f'fill("{bid}", "{target}")')
            obs, ti, done = _do_step(env, f'fill("{bid}", "{target}")')
        else:
            idx = None
            for i, e in enumerate(els):
                if e["role"]=="button" and any(w in e["name"].lower() for w in ("submit","ok","done")):
                    idx = i; break
            if idx is None:
                for i, e in enumerate(els):
                    if e["role"]=="button": idx = i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":"Submit","action_type":ACTION_CLICK,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_focus_text(env, obs, td, gf, max_steps):
    """focus-text / focus-text-2: click on textbox matching target."""
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]

    idx = None
    if target:
        # Match by name
        for i, e in enumerate(els):
            if e["role"] in ("textbox","searchbox") and target in e["name"].lower():
                idx = i; break
        # Match by nearby text
        if idx is None:
            for i, e in enumerate(els):
                if e["role"] in ("textbox","searchbox"):
                    idx = i; break
    if idx is None:
        idx = _find_by_role(els, {"textbox","searchbox"}) or 0

    bid = els[idx]["bid"]
    trans.append({"dom_texts":dt[:32],"subgoal_text":f"Focus on '{target}'","action_type":ACTION_CLICK,"element_idx":idx})
    hist.append(f'click("{bid}")')
    obs, ti, done = _do_step(env, f'click("{bid}")')
    if _check_success(ti): success = True

    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_click_dialog(env, obs, td, gf, max_steps):
    """click-dialog / click-dialog-2: find and click dialog button (OK/close/X)."""
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    for step in range(min(max_steps, 3)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]

        idx = None
        if target:
            for i, e in enumerate(els):
                if target in e["name"].lower() and e["role"] in ("button","link"):
                    idx = i; break
        if idx is None:
            for i, e in enumerate(els):
                if e["role"] == "button" and any(w in e["name"].lower()
                        for w in ("ok","close","x","dismiss","yes","no","cancel")):
                    idx = i; break
        if idx is None:
            for i, e in enumerate(els):
                if e["role"] == "button": idx = i; break
        if idx is None: break

        bid = els[idx]["bid"]
        trans.append({"dom_texts":dt[:32],"subgoal_text":f"Click dialog button","action_type":ACTION_CLICK,"element_idx":idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_click_collapsible(env, obs, td, gf, max_steps):
    """click-collapsible: click section header to expand, then click target."""
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    for step in range(min(max_steps, 5)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]

        # Try direct target match first
        idx = None
        if target:
            for i, e in enumerate(els):
                if target in e["name"].lower():
                    idx = i; break

        if idx is not None:
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":f"Click '{target}'","action_type":ACTION_CLICK,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if obs is None: break
            if _check_success(ti): success = True; break
            if done: break
        else:
            # Click a heading/generic to expand section
            idx = _find_by_role(els, {"heading","generic","link","button"}) or 0
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":"Expand section","action_type":ACTION_CLICK,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if obs is None: break
            if _check_success(ti): success = True; break
            if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_click_color(env, obs, td, gf, max_steps):
    """click-color: click element with target color."""
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]

    idx = None
    if target:
        for i, e in enumerate(els):
            if target in e["name"].lower():
                idx = i; break
    if idx is None:
        idx = 0

    bid = els[idx]["bid"]
    trans.append({"dom_texts":dt[:32],"subgoal_text":f"Click color '{target}'","action_type":ACTION_CLICK,"element_idx":idx})
    hist.append(f'click("{bid}")')
    obs, ti, done = _do_step(env, f'click("{bid}")')
    if _check_success(ti): success = True

    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_navigate_tree(env, obs, td, gf, max_steps):
    """navigate-tree: expand tree nodes to find target."""
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    for step in range(min(max_steps, 8)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]

        # Try to find target directly
        idx = None
        if target:
            for i, e in enumerate(els):
                if target in e["name"].lower() and e["role"] in ("treeitem","link","generic"):
                    idx = i; break

        if idx is not None:
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":f"Click target '{target}'","action_type":ACTION_CLICK,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if obs is None: break
            if _check_success(ti): success = True; break
            if done: break
        else:
            # Click expandable tree item (treeitem or generic with arrow)
            expand_idx = None
            for i, e in enumerate(els):
                if e["role"] in ("treeitem", "generic") and e.get("clickable", False):
                    expand_idx = i; break
            if expand_idx is None:
                expand_idx = _find_by_role(els, {"treeitem","link","generic"}) or 0
            bid = els[expand_idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":"Expand tree node","action_type":ACTION_CLICK,"element_idx":expand_idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if obs is None: break
            if _check_success(ti): success = True; break
            if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}

def _strat_use_spinner(env, obs, td, gf, max_steps):
    """use-spinner: set spinner to target value using increment/decrement."""
    trans, hist, success = [], [], False
    target_val = None
    m = re.search(r'(\d+)', td)
    if m: target_val = int(m.group(1))

    for step in range(min(max_steps, 15)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]

        # Find spinner or spinbutton
        spinner_idx = None
        for i, e in enumerate(els):
            if e["role"] in ("spinbutton",):
                spinner_idx = i; break

        if spinner_idx is not None and target_val is not None:
            bid = els[spinner_idx]["bid"]
            # Try direct fill
            trans.append({"dom_texts":dt[:32],"subgoal_text":f"Set spinner to {target_val}","action_type":ACTION_TYPE,"element_idx":spinner_idx})
            hist.append(f'fill("{bid}", "{target_val}")')
            obs, ti, done = _do_step(env, f'fill("{bid}", "{target_val}")')
            if obs is None: break
            if _check_success(ti): success = True; break
            if done: break
        else:
            # Try clicking increment/decrement buttons
            idx = None
            for i, e in enumerate(els):
                if e["role"] == "button":
                    idx = i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts":dt[:32],"subgoal_text":"Click spinner button","action_type":ACTION_CLICK,"element_idx":idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if obs is None: break
            if _check_success(ti): success = True; break
            if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}


def _strat_fallback(env, obs, td, gf, max_steps):
    trans, hist, success = [], [], False
    for step in range(min(max_steps, 3)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        idx = _find_by_role(els, {"button","link"}) or 0
        bid = els[idx]["bid"]
        trans.append({"dom_texts":dt[:32],"subgoal_text":"Click","action_type":ACTION_CLICK,"element_idx":idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions":trans,"success":success,"n_steps":len(trans),"task_desc":td,"action_history":hist}


# ═══ LLM-PROMPTED EPISODE ════════════════════════════════════════════════════

def _run_prompted(task_gym_id, planner, headless, max_steps=20, seed=42):
    """Run one episode with LLM planner + role-based action_type."""
    import gymnasium as gym

    env = gym.make(task_gym_id, headless=headless)
    obs, info = env.reset(seed=seed)

    task_desc = obs.get("goal", "Complete the task")
    goal_fields = _extract_goal_fields(task_desc)
    transitions = []
    action_history = []
    success = False
    filled_bids = set()

    for step in range(max_steps):
        bg_elements = _extract_bg_elements(obs)
        dom_texts = [el["text"] for el in bg_elements]
        dom_text_str = "\n".join(dom_texts[:20])

        plan = planner.plan(
            task_desc=task_desc,
            dom_text=dom_text_str,
            completed_waypoints=[],
            action_history=action_history[-3:],
        )

        element_idx, action_type, bg_action = _smart_action(
            plan, bg_elements, task_desc, goal_fields, filled_bids
        )

        if action_type == ACTION_TYPE:
            filled_bids.add(bg_elements[element_idx]["bid"])

        transitions.append({
            "dom_texts": dom_texts[:32],
            "subgoal_text": plan.next_subgoal,
            "action_type": action_type,
            "element_idx": element_idx,
        })
        action_history.append(bg_action[:60])

        try:
            next_obs, bg_reward, terminated, truncated, step_info = env.step(bg_action)
        except Exception:
            break

        task_info = step_info.get("task_info", {})
        done = terminated or truncated or bool(task_info.get("DONE_GLOBAL", False))
        success = bool(task_info.get("DONE_GLOBAL", False) and
                       task_info.get("REWARD_GLOBAL", 0) > 0)

        obs = next_obs
        if done:
            break

    env.close()
    return {
        "transitions": transitions,
        "success": success,
        "n_steps": len(transitions),
        "task_desc": task_desc,
        "action_history": action_history,
    }


def _smart_action(plan, elements, task_desc, goal_fields, filled_bids):
    """Determine action from element ROLE, not subgoal text."""
    subgoal = plan.next_subgoal
    subgoal_lower = subgoal.lower()
    skill = plan.skill
    fill_text_from_planner = plan.skill_params.get("fill_text", "")

    element_idx = _find_best_element(subgoal, elements)
    el = elements[element_idx]
    bid = el["bid"]
    role = el.get("role", "")
    name = el.get("name", "")
    editable = el.get("editable", False)

    TYPEABLE_ROLES = {"textbox", "searchbox", "combobox", "spinbutton"}
    SELECT_ROLES = {"option", "tab", "radio", "checkbox", "menuitem",
                    "menuitemcheckbox", "menuitemradio", "treeitem"}

    if (role in TYPEABLE_ROLES or editable) and bid not in filled_bids:
        task_needs_input = _task_needs_text_input(task_desc, goal_fields)
        if task_needs_input:
            action_type = ACTION_TYPE
        elif skill in ("fill_form", "search") or any(w in subgoal_lower for w in
                ("type", "fill", "enter", "input", "write", "set")):
            action_type = ACTION_TYPE
        else:
            action_type = ACTION_CLICK
    elif role in SELECT_ROLES:
        action_type = ACTION_SELECT
    else:
        action_type = ACTION_CLICK

    if skill in ("fill_form", "search") and action_type == ACTION_CLICK:
        for i, e in enumerate(elements):
            if e["role"] in TYPEABLE_ROLES and e["bid"] not in filled_bids:
                element_idx = i
                el = e
                bid = e["bid"]
                action_type = ACTION_TYPE
                break

    if action_type == ACTION_TYPE:
        fill_text = _get_fill_text(
            task_desc, name, fill_text_from_planner, goal_fields, role
        )
        bg_action = f'fill("{bid}", "{fill_text}")'
    elif action_type == ACTION_SCROLL:
        bg_action = "scroll(0, 300)"
    else:
        bg_action = f'click("{bid}")'

    return element_idx, action_type, bg_action


def _task_needs_text_input(task_desc, goal_fields):
    td = task_desc.lower()
    if any(w in td for w in ("enter", "type", "fill", "input", "search for",
                              "log in", "login", "username", "password",
                              "book a flight", "email")):
        return True
    if goal_fields and any(k.startswith("text_") for k in goal_fields):
        return True
    if re.findall(r"['\"]([^'\"]+)['\"]", task_desc):
        if "click" in td and "enter" not in td and "type" not in td:
            return False
        return True
    return False


def _find_best_element(subgoal, elements):
    subgoal_lower = subgoal.lower()
    best_idx = 0
    best_score = -1

    bid_match = re.search(r'bid[= ]*["\']?(\w+)', subgoal_lower)
    if bid_match:
        target_bid = bid_match.group(1)
        for i, el in enumerate(elements):
            if el["bid"] == target_bid:
                return i

    for i, el in enumerate(elements):
        score = 0
        role = el.get("role", "")
        name = el.get("name", "").lower()

        quoted = re.findall(r"['\"]([^'\"]+)['\"]", subgoal)
        for q in quoted:
            if q.lower() in name:
                score += 10
            elif name and name in q.lower():
                score += 5

        for word in subgoal_lower.split():
            if len(word) > 2 and word in name:
                score += 3

        if role in ("button", "link", "textbox", "combobox", "checkbox", "tab"):
            score += 1

        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx


def _get_fill_text(task_desc, element_name, planner_fill_text, goal_fields, role):
    if planner_fill_text and planner_fill_text not in ("", "test", "null", "None"):
        return planner_fill_text
    el_lower = element_name.lower()
    if goal_fields:
        for key, val in goal_fields.items():
            if key in el_lower or el_lower in key:
                return val
        if "password" in el_lower or "pass" in el_lower:
            for key in ("password", "pass"):
                if key in goal_fields:
                    return goal_fields[key]
        if any(k in el_lower for k in ("user", "login", "email")):
            for key in ("username", "user", "login", "email"):
                if key in goal_fields:
                    return goal_fields[key]
        if "date" in el_lower:
            for key, val in goal_fields.items():
                if "date" in key:
                    return val
        if "time" in el_lower:
            for key, val in goal_fields.items():
                if "time" in key:
                    return val
        for key in sorted(goal_fields.keys()):
            if key.startswith("text_"):
                return goal_fields[key]
        if goal_fields:
            return list(goal_fields.values())[0]
    task_lower = task_desc.lower()
    if "password" in el_lower:
        m = re.search(r"password\s*[:\s]*['\"]([^'\"]+)['\"]", task_lower)
        if m: return m.group(1)
    if any(k in el_lower for k in ("user", "login", "email")):
        m = re.search(r"(?:username|user|login|email)\s*[:\s]*['\"]([^'\"]+)['\"]", task_lower)
        if m: return m.group(1)
    m = re.search(r'(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})', task_desc)
    if m: return m.group(1)
    m = re.search(r'(\d{1,2}:\d{2})', task_desc)
    if m: return m.group(1)
    matches = re.findall(r"['\"]([^'\"]+)['\"]", task_desc)
    if matches: return matches[0]
    words = task_desc.strip().split()
    return words[-1] if words else "test"


def _extract_goal_fields(goal):
    fields = {}
    pairs = re.findall(r"(\w+)\s*[:\s]*['\"]([^'\"]+)['\"]", goal)
    for key, val in pairs:
        fields[key.lower()] = val
    if not fields:
        quotes = re.findall(r"['\"]([^'\"]+)['\"]", goal)
        for i, q in enumerate(quotes):
            fields[f"text_{i}"] = q
    dates = re.findall(r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})", goal)
    for i, d in enumerate(dates):
        fields[f"date_{i}"] = d
    times = re.findall(r"(\d{1,2}:\d{2}(?:\s*[AP]M)?)", goal, re.IGNORECASE)
    for i, t in enumerate(times):
        fields[f"time_{i}"] = t
    return fields


def _extract_bg_elements(obs, max_elements=64):
    INTERACTIVE_ROLES = {
        "button", "link", "textbox", "searchbox", "combobox",
        "checkbox", "radio", "option", "menuitem", "tab",
        "switch", "spinbutton", "slider", "cell", "gridcell",
        "treeitem", "menuitemcheckbox", "menuitemradio",
    }
    INCLUDE_IF_NAMED = {"generic", "group", "listitem", "heading", "img"}

    nodes = obs.get("axtree_object", {}).get("nodes", [])
    extra = obs.get("extra_element_properties", {})
    elements = []

    for node in nodes:
        bid = node.get("browsergym_id")
        if not bid:
            continue
        role_obj = node.get("role", {})
        role = role_obj.get("value", "unknown") if isinstance(role_obj, dict) else str(role_obj)
        name_obj = node.get("name", {})
        name = name_obj.get("value", "") if isinstance(name_obj, dict) else str(name_obj)

        props_list = node.get("properties", [])
        props = {}
        for p in props_list:
            pname = p.get("name", "")
            pval = p.get("value", {}).get("value", "")
            props[pname] = pval

        el_extra = extra.get(bid, {})
        visibility = el_extra.get("visibility", 0)
        clickable = el_extra.get("clickable", False)

        is_interactive = role in INTERACTIVE_ROLES
        is_named_generic = role in INCLUDE_IF_NAMED and name.strip()
        is_focusable = props.get("focusable", False)
        is_editable = "editable" in props

        if not (is_interactive or clickable or is_named_generic or is_focusable or is_editable):
            continue
        if visibility < 0.1 and not is_interactive:
            continue

        text_parts = [f"[{role}]"]
        if name:
            text_parts.append(f'"{name}"')
        text_parts.append(f"(bid={bid})")
        if props.get("editable"):
            text_parts.append("[editable]")
        text = " ".join(text_parts)

        elements.append({
            "bid": bid, "role": role, "name": name, "text": text,
            "clickable": clickable, "editable": "editable" in props,
        })
        if len(elements) >= max_elements:
            break

    return elements or [{"bid": "0", "role": "generic", "name": "", "text": "[empty]",
                         "clickable": False, "editable": False}]


# ═══ SFT TRAINING ═════════════════════════════════════════════════════════════

def sft_executor(args):
    """Phase 2: SFT the executor on collected demonstrations."""
    from webagent_rl_plus.executor.policy import ExecutorPolicy

    demos_path = args.demos_path or "outputs/demos.json"
    print(f"=== SFT TRAINING v4: loading demos from {demos_path} ===")

    with open(demos_path) as f:
        data = json.load(f)

    demos = data["demos"]
    print(f"Loaded {len(demos)} successful episodes")

    all_transitions = []
    for demo in demos:
        n_steps = max(1, demo["n_steps"])
        weight = 1.0 / n_steps
        for t in demo["transitions"]:
            t["sft_weight"] = weight
            all_transitions.append(t)

    act_dist = {}
    for t in all_transitions:
        at = t["action_type"]
        act_dist[at] = act_dist.get(at, 0) + 1
    type_names = {0: "CLICK", 1: "TYPE", 2: "SCROLL", 3: "SELECT"}
    print(f"Total transitions: {len(all_transitions)}")
    print(f"Action type distribution:")
    for at in sorted(act_dist):
        print(f"  {type_names.get(at, at)}: {act_dist[at]}")

    # Upsample rare action types
    if act_dist:
        mx = max(act_dist.values())
        upsampled = list(all_transitions)
        for at, cnt in act_dist.items():
            if cnt < mx // 2:
                samples = [t for t in all_transitions if t["action_type"] == at]
                n_extra = min(mx // 2 - cnt, len(samples) * 3)
                upsampled.extend(random.choices(samples, k=n_extra))
                print(f"  Upsampled {type_names.get(at, at)}: {cnt} -> {cnt + n_extra}")
        all_transitions = upsampled
    print(f"Final training set: {len(all_transitions)} transitions")

    if len(all_transitions) < 10:
        print("Not enough demos for SFT. Collect more episodes.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_mode = args.encoder_mode or "simple"
    policy = ExecutorPolicy(
        hidden_dim=args.hidden_dim,
        n_action_types=4,
        encoder_mode=encoder_mode,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.sft_lr,
        weight_decay=0.01,
    )

    n_epochs = args.epochs
    batch_size = 32
    steps_per_epoch = max(1, len(all_transitions) // batch_size)
    total_steps = steps_per_epoch * n_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=args.sft_lr * 0.01
    )

    for epoch in range(n_epochs):
        random.shuffle(all_transitions)
        total_loss = 0.0
        total_type_correct = 0
        total_elem_correct = 0
        n_samples = 0
        n_batches = 0

        for i in range(0, len(all_transitions), batch_size):
            batch = all_transitions[i:i+batch_size]
            batch_loss = torch.tensor(0.0, device=device, requires_grad=True)

            for t in batch:
                dom_texts = t["dom_texts"][:32]
                subgoal = t["subgoal_text"]
                target_type = t["action_type"]
                target_elem = min(t["element_idx"], len(dom_texts) - 1)

                if not dom_texts:
                    continue

                out = policy.forward(dom_texts, subgoal)

                type_target = torch.tensor(target_type, device=device)
                type_loss = torch.nn.functional.cross_entropy(
                    out["action_type_logits"].unsqueeze(0), type_target.unsqueeze(0)
                )

                elem_target = torch.tensor(target_elem, device=device)
                if out["element_logits"].numel() > 1:
                    elem_loss = torch.nn.functional.cross_entropy(
                        out["element_logits"].unsqueeze(0), elem_target.unsqueeze(0)
                    )
                else:
                    elem_loss = torch.tensor(0.0, device=device)

                batch_loss = batch_loss + (type_loss + elem_loss) * t.get("sft_weight", 1.0)

                pred_type = out["action_type_logits"].argmax().item()
                pred_elem = out["element_logits"].argmax().item()
                total_type_correct += int(pred_type == target_type)
                total_elem_correct += int(pred_elem == target_elem)
                n_samples += 1

            batch_loss = batch_loss / max(len(batch), 1)
            optimizer.zero_grad()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += batch_loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        type_acc = total_type_correct / max(n_samples, 1) * 100
        elem_acc = total_elem_correct / max(n_samples, 1) * 100
        cur_lr = scheduler.get_last_lr()[0]
        print(f"  Epoch {epoch+1}/{n_epochs}: loss={avg_loss:.4f} | "
              f"type_acc={type_acc:.1f}% | elem_acc={elem_acc:.1f}% | lr={cur_lr:.2e}")

    ckpt_path = args.ckpt_path or "outputs/sft_executor.pt"
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    torch.save(policy.state_dict(), ckpt_path)
    print(f"\n=== SFT v4 DONE. Checkpoint saved to: {ckpt_path} ===")
    print(f"Use with PPO: add 'sft_checkpoint={ckpt_path}' to config")


def main():
    parser = argparse.ArgumentParser(description="Collect demos and SFT executor v4")
    parser.add_argument("--phase", choices=["collect", "sft", "both"], default="both")
    parser.add_argument("--n_episodes", type=int, default=50,
                        help="Episodes per task for collection")
    parser.add_argument("--max_steps", type=int, default=20,
                        help="Max steps per episode")
    parser.add_argument("--model_name", default="/models/Qwen3-8B",
                        help="LLM model path")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--demos_path", default="outputs/demos_v4.json")
    parser.add_argument("--ckpt_path", default="outputs/sft_v18.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--sft_lr", type=float, default=3e-5)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--encoder_mode", default="deberta")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.phase in ("collect", "both"):
        collect_demos(args)

    if args.phase in ("sft", "both"):
        sft_executor(args)


if __name__ == "__main__":
    main()
