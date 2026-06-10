#!/usr/bin/env python3
"""collect_and_sft.py v5 — Maximum SFT performance overhaul.

Key improvements over v4:
  1. QWEN3 THINKING MODE — enable_thinking=True for dramatically better plans
  2. SELF-REFLECTION — on failure, retry with error context (up to 2 retries)
  3. STRUCTURED FEW-SHOT PROMPTS — task-specific examples in LLM prompt
  4. FUZZY MATCHING — for click-checkboxes-soft (semantic similarity via word overlap)
  5. TASK-BALANCED SFT — ensures all tasks represented, not just easy ones
  6. FOCAL LOSS — upweights hard examples (low-confidence predictions)
  7. MORE EPOCHS + EARLY STOPPING — 25 epochs with patience=5 on val loss
  8. DATA AUGMENTATION — element order permutation, subgoal paraphrasing
  9. ITERATIVE COLLECTION — round 1 = hardcoded+LLM, round 2 = policy-guided
  10. MULTI-SEED — run each task with diverse seeds for DOM variation

Usage:
    python collect_and_sft_v5.py --phase both --n_episodes 80 --epochs 25
    python collect_and_sft_v5.py --phase collect --round 2 --policy_ckpt outputs/sft_v5_r1.pt
"""

import argparse, json, os, random, re, time, math, copy
from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import numpy as np
import torch
import torch.nn.functional as F

# ── TASK DEFINITIONS (aligned with train_miniwob.py v21) ─────────────────────
TASKS_EASY = [
    "click-button", "click-dialog", "focus-text", "enter-text",
    "login-user", "click-option", "click-checkboxes", "click-dialog-2",
    "click-collapsible", "click-button-sequence", "enter-text-dynamic",
]
TASKS_MEDIUM = [
    "use-spinner", "click-tab", "click-color", "focus-text-2",
    "click-widget", "navigate-tree", "click-link", "click-checkboxes-soft",
]
TASKS_HARD = []
TASKS_EXCLUDED = [
    "click-tab-2", "social-media", "email-inbox", "search-engine",
    "enter-date", "enter-time", "buy-ticket", "book-flight", "choose-date",
]
ALL_TASKS = TASKS_EASY + TASKS_MEDIUM + TASKS_HARD + TASKS_EXCLUDED

# 22 tasks with hardcoded strategies
HARDCODED_TASKS = {
    "click-option", "click-button-sequence", "login-user",
    "search-engine", "enter-date", "enter-time",
    "click-tab", "click-tab-2", "click-checkboxes", "click-checkboxes-soft",
    "enter-text", "enter-text-dynamic", "focus-text", "focus-text-2",
    "click-dialog", "click-dialog-2", "click-widget", "click-collapsible",
    "click-color", "click-link", "navigate-tree", "use-spinner",
    "click-button",  # v5: add trivial ones too for more data
}

ACTION_CLICK = 0; ACTION_TYPE = 1; ACTION_SCROLL = 2; ACTION_SELECT = 3

# ═══════════════════════════════════════════════════════════════════════════════
# PART 1: DEMO COLLECTION
# ═══════════════════════════════════════════════════════════════════════════════
def _save_demos(path, demos, existing_demos, stats):
    """Save demos incrementally after each task."""
    all_demos = existing_demos + demos
    seen = set()
    unique = []
    for d in all_demos:
        key = (d.get("task_desc", ""), tuple(d.get("action_history", [])))
        if key not in seen:
            seen.add(key)
            unique.append(d)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump({"demos": unique, "stats": stats}, f)

def collect_demos(args):
    import gymnasium as gym
    import browsergym.miniwob
    from webagent_rl_plus.planner.llm_planner import build_planner

    round_num = getattr(args, 'round', 1)
    print(f"=== COLLECTING DEMOS v5 (round {round_num}): "
          f"{args.n_episodes} eps/task, {len(ALL_TASKS)} tasks ===")

    # v5: Build planner with THINKING MODE enabled
    llm_config = {
        "model_name": args.model_name,
        "attn_implementation": "eager",
        "max_new_tokens": 2048,  # v5.2: enough for thinking + JSON
        "prompt_cache_size": 32,
        "enable_thinking": True,  # v5.2: RE-ENABLED — planner now handles <think> properly
    }
    planner = build_planner(llm_config, use_llm=True)

    # v5: Optional policy for round 2 (policy-guided collection)
    policy = None
    if round_num >= 2 and hasattr(args, 'policy_ckpt') and args.policy_ckpt:
        from webagent_rl_plus.executor.policy import ExecutorPolicy
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        policy = ExecutorPolicy(
            hidden_dim=args.hidden_dim, n_action_types=4,
            encoder_mode=args.encoder_mode,
        ).to(device)
        ckpt = torch.load(args.policy_ckpt, map_location=device)
        policy.load_state_dict(ckpt, strict=False)
        policy.eval()
        print(f"  Round 2: loaded policy from {args.policy_ckpt}")

    # v5: Load existing demos to accumulate
    existing_demos = []
    if round_num >= 2 and os.path.exists(args.demos_path):
        with open(args.demos_path) as f:
            existing_demos = json.load(f).get("demos", [])
        print(f"  Loaded {len(existing_demos)} existing demos to accumulate")

    demos, stats = [], {"total": 0, "success": 0, "by_task": {}}

    for task_name in ALL_TASKS:
        task_gym_id = f"browsergym/miniwob.{task_name}"
        if task_gym_id not in gym.envs.registry:
            print(f"\n--- {task_name} --- SKIPPED (not registered)")
            stats["by_task"][task_name] = {"total": 0, "success": 0, "sr": 0}
            continue

        # v5: Scale episodes by difficulty, skip LLM-only excluded tasks
        if task_name in TASKS_EXCLUDED and task_name not in HARDCODED_TASKS:
            print(f"\n--- {task_name} --- SKIPPED (LLM excluded)")
            stats["by_task"][task_name] = {"total": 0, "success": 0, "sr": 0}
            continue
        elif task_name in TASKS_EXCLUDED:
            n_eps = args.n_episodes  # HC excluded tasks
        elif task_name in TASKS_HARD:
            n_eps = args.n_episodes * 2
        else:
            n_eps = args.n_episodes

        use_hc = task_name in HARDCODED_TASKS
        use_policy = (policy is not None and round_num >= 2)
        method = "HC" if use_hc else ("POL+LLM" if use_policy else "LLM")
        print(f"\n--- {task_name} ({n_eps} eps, {method}) ---")

        task_demos, task_success = [], 0

        for ep in range(n_eps):
            # v5: Diverse seeds for DOM variation
            seed = args.seed + ep * 137 + hash(task_name) % 1000

            try:
                if use_hc:
                    result = _run_hardcoded(task_gym_id, task_name, args.headless,
                                           args.max_steps, seed)
                elif use_policy:
                    result = _run_policy_guided(task_gym_id, planner, policy,
                                               args.headless, args.max_steps, seed)
                else:
                    result = _run_prompted_v5(task_gym_id, task_name, planner,
                                             args.headless, args.max_steps, seed)

                stats["total"] += 1
                if result["success"]:
                    task_success += 1
                    task_demos.append(result)
                    if task_success <= 3:
                        tn = {0:"CLK",1:"TYP",2:"SCR",3:"SEL"}
                        acts = ",".join(tn.get(t["action_type"],"?") for t in result["transitions"])
                        print(f"  ep {ep}: OK ({result['n_steps']} steps, {acts})")
                else:
                    # v5: SELF-REFLECTION — retry failed episodes with error context
                    if not use_hc and ep % 3 == 0:  # Retry every 3rd failure
                        result2 = _run_prompted_v5(
                            task_gym_id, task_name, planner,
                            args.headless, args.max_steps, seed + 1,
                            prev_failure=result
                        )
                        stats["total"] += 1
                        if result2["success"]:
                            task_success += 1
                            task_demos.append(result2)
                            if task_success <= 3:
                                print(f"  ep {ep}: OK on RETRY")

            except Exception as e:
                if ep < 2: print(f"  ep {ep}: ERROR {e}")

        stats["success"] += task_success
        sr = task_success / max(1, n_eps) * 100
        stats["by_task"][task_name] = {"total": n_eps, "success": task_success, "sr": sr}

        # v5: Keep ALL successful demos (sorted by shortest first)
        task_demos.sort(key=lambda d: d["n_steps"])
        demos.extend(task_demos)
        print(f"  -> {task_name}: {task_success}/{n_eps} = {sr:.0f}% ({len(task_demos)} demos)")
        # v5.2: Save after each task so nothing is lost on stop
        _save_demos(args.demos_path, demos, existing_demos, stats)

    # v5: Merge with existing demos (round 2+)
    all_demos = existing_demos + demos
    # Deduplicate by (task_desc, action_history)
    seen = set()
    unique_demos = []
    for d in all_demos:
        key = (d.get("task_desc", ""), tuple(d.get("action_history", [])))
        if key not in seen:
            seen.add(key)
            unique_demos.append(d)
    all_demos = unique_demos

    os.makedirs(os.path.dirname(args.demos_path) or ".", exist_ok=True)
    with open(args.demos_path, "w") as f:
        json.dump({"demos": all_demos, "stats": stats}, f, indent=2)

    print(f"\n=== DONE: {stats['success']}/{stats['total']} success, "
          f"{len(all_demos)} total demos (accumulated) ===")
    print(f"\nPer-task SR:")
    for t, s in sorted(stats["by_task"].items(), key=lambda x: -x[1]["sr"]):
        print(f"  {t}: {s['sr']:.0f}% ({s['success']}/{s['total']})")
    return args.demos_path


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2: HARDCODED STRATEGIES (improved from v4)
# ═══════════════════════════════════════════════════════════════════════════════

def _run_hardcoded(task_gym_id, task_name, headless, max_steps, seed):
    import gymnasium as gym
    env = gym.make(task_gym_id, headless=headless)
    obs, info = env.reset(seed=seed)
    td = obs.get("goal", "")
    gf = _extract_goal_fields(td)

    fn = {
        "click-button": _strat_click_target,
        "click-option": _strat_click_option,
        "click-button-sequence": _strat_btn_seq,
        "login-user": _strat_login,
        "search-engine": _strat_search,
        "enter-date": _strat_enter_date,
        "enter-time": _strat_enter_time,
        "click-tab": _strat_click_target,
        "click-tab-2": _strat_click_tab2,  # v5.1: dedicated tab-iteration strategy
        "click-checkboxes": _strat_checkboxes,
        "click-checkboxes-soft": _strat_checkboxes_soft,  # v5: dedicated fuzzy strategy
        "enter-text": _strat_enter_text,
        "enter-text-dynamic": _strat_enter_text_dynamic,  # v5: dedicated strategy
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
    for i, e in enumerate(els):
        if e["role"] in roles: return i
    return None

def _find_by_name_containing(els, text, roles=None):
    text_l = text.lower()
    for i, e in enumerate(els):
        if roles and e["role"] not in roles: continue
        if text_l in e["name"].lower(): return i
    return None

# v5: Fuzzy name matching (word overlap ratio)
def _fuzzy_match_score(target, name):
    """Return 0-1 similarity between target and element name."""
    if not target or not name:
        return 0.0
    target_l = target.lower()
    name_l = name.lower()
    # Exact substring
    if target_l in name_l:
        return 1.0
    # Word overlap
    target_words = set(target_l.split())
    name_words = set(name_l.split())
    if not target_words:
        return 0.0
    overlap = target_words & name_words
    if overlap:
        return len(overlap) / len(target_words)
    # Character-level similarity
    return SequenceMatcher(None, target_l, name_l).ratio()


# v5.1: Parse "Select X, Y, Z and click Submit" without quotes
def _parse_select_targets(goal_text):
    """Extract target names from goals like 'Select Jc, s6WcI, XMHY and click Submit.'"""
    # First try quoted targets
    quoted = re.findall(r"['\"]([^'\"]+)['\"]", goal_text)
    if quoted:
        return [t.strip() for t in quoted if t.strip().lower() not in ("submit", "ok", "done")]
    # Pattern: "Select <targets> and click Submit"
    m = re.match(r"(?:Select|Check|Choose|Pick)\s+(.+?)\s+and\s+(?:click|press|hit)\s+",
                 goal_text, re.IGNORECASE)
    if m:
        parts = re.split(r'\s*,\s*|\s+and\s+', m.group(1))
        return [p.strip() for p in parts if p.strip()]
    # Fallback
    m = re.search(r"(?:Select|Check)\s+(.+?)(?:\s+and\s+|\.\s*$)", goal_text, re.I)
    if m:
        parts = re.split(r'\s*,\s*', m.group(1))
        return [p.strip() for p in parts if p.strip()]
    return []


# ── Improved strategies ──────────────────────────────────────────────────────

def _strat_click_target(env, obs, td, gf, max_steps):
    """Generic click-target: click-button, click-tab, click-widget, click-link."""
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    for step in range(min(max_steps, 3)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]

        idx = None
        if target:
            # Exact match
            for i, e in enumerate(els):
                if target in e["name"].lower():
                    idx = i; break
            # Fuzzy match
            if idx is None:
                best_score, best_i = 0, None
                for i, e in enumerate(els):
                    score = _fuzzy_match_score(target, e["name"])
                    if score > best_score and score > 0.4:
                        best_score = score; best_i = i
                if best_i is not None: idx = best_i
        if idx is None:
            idx = _find_by_role(els, {"tab", "link", "button"}) or 0

        bid = els[idx]["bid"]
        at = ACTION_SELECT if els[idx]["role"] in ("tab", "option", "radio") else ACTION_CLICK
        trans.append({"dom_texts": dt[:32], "subgoal_text": f"Click '{target}'",
                      "action_type": at, "element_idx": idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_checkboxes_soft(env, obs, td, gf, max_steps):
    """v5: click-checkboxes-soft with FUZZY matching.
    
    This task uses phrases like 'Select words similar to happy' — needs semantic matching.
    The checkboxes contain words, some are synonyms/related to the target.
    """
    trans, hist, success = [], [], False
    
    # Extract target concept from goal
    target_words = []
    # Pattern: "Select words similar to X" or "Select X, Y, Z"
    m = re.search(r"similar to\s+['\"]?(\w+)", td, re.I)
    if m:
        target_words = [m.group(1).lower()]
    else:
        target_words = [w.lower() for w in re.findall(r"['\"]([^'\"]+)['\"]", td)]
    
    if not target_words:
        # Fallback: extract quoted words
        target_words = re.findall(r'\b\w+\b', td.lower())
    
    # v5: Build a simple synonym/similarity map for common MiniWob words
    WORD_GROUPS = {
        "happy": {"happy", "glad", "joyful", "cheerful", "pleased", "delighted", "content", "elated", "merry", "jolly"},
        "sad": {"sad", "unhappy", "sorrowful", "gloomy", "depressed", "miserable", "melancholy", "blue", "down", "upset"},
        "big": {"big", "large", "huge", "enormous", "giant", "vast", "massive", "immense", "great"},
        "small": {"small", "tiny", "little", "miniature", "minute", "petite", "slight", "compact"},
        "fast": {"fast", "quick", "rapid", "swift", "speedy", "hasty", "brisk", "fleet"},
        "slow": {"slow", "sluggish", "leisurely", "gradual", "unhurried", "plodding"},
        "good": {"good", "great", "excellent", "fine", "nice", "wonderful", "superb", "splendid"},
        "bad": {"bad", "terrible", "awful", "horrible", "dreadful", "poor", "lousy", "atrocious"},
        "hot": {"hot", "warm", "burning", "scorching", "boiling", "heated", "fiery", "sizzling"},
        "cold": {"cold", "cool", "chilly", "freezing", "icy", "frosty", "frigid", "arctic"},
        "old": {"old", "ancient", "elderly", "aged", "vintage", "antique", "senior"},
        "new": {"new", "fresh", "modern", "novel", "recent", "contemporary", "latest"},
        "hard": {"hard", "difficult", "tough", "challenging", "demanding", "arduous"},
        "easy": {"easy", "simple", "effortless", "straightforward", "uncomplicated"},
        "angry": {"angry", "furious", "mad", "enraged", "irate", "livid", "wrathful"},
        "scared": {"scared", "afraid", "frightened", "terrified", "fearful", "alarmed"},
        "pretty": {"pretty", "beautiful", "lovely", "attractive", "gorgeous", "stunning"},
        "ugly": {"ugly", "hideous", "unsightly", "grotesque", "unattractive"},
        "smart": {"smart", "intelligent", "clever", "bright", "brilliant", "wise", "sharp"},
        "stupid": {"stupid", "dumb", "foolish", "silly", "idiotic", "dim"},
        "strong": {"strong", "powerful", "mighty", "robust", "sturdy", "tough"},
        "weak": {"weak", "feeble", "frail", "delicate", "fragile", "flimsy"},
        "loud": {"loud", "noisy", "thunderous", "booming", "deafening", "blaring"},
        "quiet": {"quiet", "silent", "hushed", "muted", "still", "peaceful", "calm"},
        "rich": {"rich", "wealthy", "affluent", "prosperous", "opulent"},
        "poor": {"poor", "impoverished", "destitute", "needy", "broke"},
    }
    
    def is_similar(word, targets):
        """Check if word is similar to any target."""
        word_l = word.lower().strip()
        for t in targets:
            t_l = t.lower().strip()
            # Direct match
            if word_l == t_l: return True
            # Synonym group match
            for group_key, group_words in WORD_GROUPS.items():
                if t_l in group_words and word_l in group_words:
                    return True
                if t_l == group_key and word_l in group_words:
                    return True
            # High fuzzy similarity
            if SequenceMatcher(None, word_l, t_l).ratio() > 0.8:
                return True
        return False

    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]
    clicked = 0

    for i, e in enumerate(els):
        if e["role"] not in ("checkbox", "option", "generic", "listitem"):
            continue
        name = e["name"].strip()
        if not name: continue
        
        if is_similar(name, target_words):
            bid = e["bid"]
            trans.append({"dom_texts": dt[:32],
                         "subgoal_text": f"Check '{name}' (similar to '{','.join(target_words)}')",
                         "action_type": ACTION_CLICK, "element_idx": i})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            clicked += 1
            if obs is None or _check_success(ti) or done:
                success = _check_success(ti) if ti else False
                if success: break
                if done: break
            els = _extract_bg_elements(obs)
            dt = [e["text"] for e in els]

    # Submit
    if clicked > 0 and not success:
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        idx = None
        for i, e in enumerate(els):
            if e["role"] == "button" and any(w in e["name"].lower() for w in ("submit", "ok", "done")):
                idx = i; break
        if idx is None:
            for i, e in enumerate(els):
                if e["role"] == "button": idx = i; break
        if idx is not None:
            bid = els[idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": "Submit",
                         "action_type": ACTION_CLICK, "element_idx": idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if _check_success(ti): success = True

    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_checkboxes(env, obs, td, gf, max_steps):
    """click-checkboxes: targets are UNQUOTED — 'Select Nb and click Submit.'"""
    trans, hist, success = [], [], False
    targets = _parse_select_targets(td)
    if not targets:
        m = re.search(r'Select\s+(\S+)', td, re.I)
        if m: targets = [m.group(1)]
    targets_lower = [t.lower() for t in targets]

    for target in targets_lower:
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        found = False
        for i, e in enumerate(els):
            if e["role"] == "checkbox" and e["name"].lower() == target:
                bid = e["bid"]
                trans.append({"dom_texts": dt[:32], "subgoal_text": f"Check '{target}'",
                             "action_type": ACTION_CLICK, "element_idx": i})
                hist.append(f'click("{bid}")')
                obs, ti, done = _do_step(env, f'click("{bid}")')
                found = True
                if obs is None or _check_success(ti) or done:
                    success = _check_success(ti) if ti else False
                    break
                break
        if not found:
            for i, e in enumerate(els):
                if e["role"] == "checkbox" and target in e["name"].lower():
                    bid = e["bid"]
                    trans.append({"dom_texts": dt[:32], "subgoal_text": f"Check '{target}'",
                                 "action_type": ACTION_CLICK, "element_idx": i})
                    hist.append(f'click("{bid}")')
                    obs, ti, done = _do_step(env, f'click("{bid}")')
                    found = True
                    if obs is None or _check_success(ti) or done:
                        success = _check_success(ti) if ti else False
                        break
                    break
        if success: break

    if not success and trans:
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        idx = None
        for i, e in enumerate(els):
            if e["role"] == "button" and "submit" in e["name"].lower():
                idx = i; break
        if idx is None:
            for i, e in enumerate(els):
                if e["role"] == "button": idx = i; break
        if idx is not None:
            bid = els[idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": "Submit",
                         "action_type": ACTION_CLICK, "element_idx": idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if _check_success(ti): success = True

    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_enter_text_dynamic(env, obs, td, gf, max_steps):
    """v5: enter-text-dynamic — the text to enter appears on the page, not in goal."""
    trans, hist, success = [], [], False
    
    # The dynamic text is usually shown as a label/heading on the page
    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]
    
    # Find the displayed text (usually in a heading or generic element)
    displayed_text = ""
    for e in els:
        if e["role"] in ("heading", "generic", "group") and e["name"].strip():
            name = e["name"].strip()
            # Skip navigation/structural elements
            if len(name) > 1 and not any(w in name.lower() for w in ("submit", "ok", "cancel", "close")):
                displayed_text = name
                break
    
    # Also try to extract from goal
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1)
    
    # Use displayed text if no quoted target in goal
    fill_value = target if target else displayed_text
    if not fill_value:
        fill_value = "test"
    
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
            trans.append({"dom_texts": dt[:32], "subgoal_text": f"Enter '{fill_value}'",
                         "action_type": ACTION_TYPE, "element_idx": idx})
            hist.append(f'fill("{bid}", "{fill_value}")')
            obs, ti, done = _do_step(env, f'fill("{bid}", "{fill_value}")')
        else:
            idx = None
            for i, e in enumerate(els):
                if e["role"] == "button" and any(w in e["name"].lower() for w in ("submit", "ok", "done")):
                    idx = i; break
            if idx is None:
                for i, e in enumerate(els):
                    if e["role"] == "button": idx = i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": "Submit",
                         "action_type": ACTION_CLICK, "element_idx": idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


# ── Strategies from v4 (kept, with minor improvements) ──────────────────────

def _strat_click_option(env, obs, td, gf, max_steps):
    """click-option: elements are RADIO buttons, not combobox. Targets unquoted."""
    trans, hist, success = [], [], False
    targets = _parse_select_targets(td)
    if not targets:
        m = re.search(r'Select\s+(\S+)', td, re.I)
        if m: targets = [m.group(1)]
    target = targets[0].lower() if targets else ""

    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]

    # Find radio/checkbox/option matching target
    idx = None
    for i, e in enumerate(els):
        if e["role"] in ("radio", "checkbox", "option", "menuitem") and e["name"].lower() == target:
            idx = i; break
    if idx is None:
        for i, e in enumerate(els):
            if e["role"] in ("radio", "checkbox", "option", "menuitem") and target in e["name"].lower():
                idx = i; break
    if idx is None and target:
        best_score, best_i = 0, None
        for i, e in enumerate(els):
            if e["role"] in ("radio", "checkbox", "option", "menuitem"):
                score = SequenceMatcher(None, target, e["name"].lower()).ratio()
                if score > best_score and score > 0.5:
                    best_score = score; best_i = i
        if best_i is not None: idx = best_i

    if idx is not None:
        bid = els[idx]["bid"]
        trans.append({"dom_texts": dt[:32], "subgoal_text": f"Select '{target}'",
                     "action_type": ACTION_CLICK, "element_idx": idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if _check_success(ti): success = True

        if not success and not done and obs is not None:
            els = _extract_bg_elements(obs)
            dt = [e["text"] for e in els]
            sub_idx = None
            for i, e in enumerate(els):
                if e["role"] == "button" and "submit" in e["name"].lower():
                    sub_idx = i; break
            if sub_idx is None:
                for i, e in enumerate(els):
                    if e["role"] == "button": sub_idx = i; break
            if sub_idx is not None:
                bid = els[sub_idx]["bid"]
                trans.append({"dom_texts": dt[:32], "subgoal_text": "Submit",
                             "action_type": ACTION_CLICK, "element_idx": sub_idx})
                hist.append(f'click("{bid}")')
                obs, ti, done = _do_step(env, f'click("{bid}")')
                if _check_success(ti): success = True

    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_btn_seq(env, obs, td, gf, max_steps):
    trans, hist, success = [], [], False
    names = re.findall(r"button\s+(\w+)", td, re.I)
    if not names: names = re.findall(r"['\"]([^'\"]+)['\"]", td)

    for step in range(min(max_steps, len(names) + 1)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        tgt = names[step].lower() if step < len(names) else ""
        idx = None
        for i, e in enumerate(els):
            if e["role"] == "button" and tgt in e["name"].lower(): idx = i; break
        if idx is None:
            for i, e in enumerate(els):
                if e["role"] == "button" and any(w in e["name"].lower() for w in tgt.split() if len(w) > 1):
                    idx = i; break
        if idx is None: break
        bid = els[idx]["bid"]
        trans.append({"dom_texts": dt[:32], "subgoal_text": f"Click '{tgt}' ({step+1}/{len(names)})",
                     "action_type": ACTION_CLICK, "element_idx": idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_login(env, obs, td, gf, max_steps):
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
            for i, e in enumerate(els):
                if e["role"] == "button" and any(w in e["name"].lower() for w in ("submit", "login", "log in", "sign")):
                    idx = i; break
            if idx is None:
                for i, e in enumerate(els):
                    if e["role"] == "button": idx = i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": "Click submit",
                         "action_type": ACTION_CLICK, "element_idx": idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
        else:
            idx = None
            for i, e in enumerate(els):
                if e["role"] in ("textbox", "searchbox") and ft in e["name"].lower():
                    idx = i; break
            if idx is None:
                tbs = [(i, e) for i, e in enumerate(els) if e["role"] in ("textbox", "searchbox")]
                if ft == "username" and len(tbs) >= 1: idx = tbs[0][0]
                elif ft == "password" and len(tbs) >= 2: idx = tbs[1][0]
                elif tbs: idx = tbs[0][0]
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": f"Fill {ft}",
                         "action_type": ACTION_TYPE, "element_idx": idx})
            hist.append(f'fill("{bid}", "{fv}")')
            obs, ti, done = _do_step(env, f'fill("{bid}", "{fv}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_search(env, obs, td, gf, max_steps):
    """search-engine: enter query, click Search, then click Nth result link."""
    trans, hist, success = [], [], False
    query = ""
    m = re.search(r'"([^"]+)"', td)
    if m: query = m.group(1)
    if not query:
        m = re.search(r"'([^']+)'", td)
        if m: query = m.group(1)
    if not query: query = gf.get("text_0", "test")
    result_num = 1
    m = re.search(r'(\d+)(?:st|nd|rd|th)\s+(?:search\s+)?result', td, re.I)
    if m: result_num = int(m.group(1))

    for step in range(min(max_steps, 6)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        if step == 0:
            idx = None
            for i, e in enumerate(els):
                if e["role"] in ("textbox", "searchbox", "combobox"): idx = i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": f"Search '{query}'",
                         "action_type": ACTION_TYPE, "element_idx": idx})
            hist.append(f'fill("{bid}", "{query}")')
            obs, ti, done = _do_step(env, f'fill("{bid}", "{query}")')
        elif step == 1:
            idx = None
            for i, e in enumerate(els):
                if e["role"] == "button" and "search" in e["name"].lower():
                    idx = i; break
            if idx is None:
                for i, e in enumerate(els):
                    if e["role"] == "button": idx = i; break
            if idx is not None:
                bid = els[idx]["bid"]
                trans.append({"dom_texts": dt[:32], "subgoal_text": "Click Search",
                             "action_type": ACTION_CLICK, "element_idx": idx})
                hist.append(f'click("{bid}")')
                obs, ti, done = _do_step(env, f'click("{bid}")')
            else:
                hist.append('press("Enter")')
                obs, ti, done = _do_step(env, 'press("Enter")')
        else:
            links = [(i, e) for i, e in enumerate(els) if e["role"] == "link"]
            target_idx = result_num - 1
            if target_idx < len(links):
                idx = links[target_idx][0]
                bid = els[idx]["bid"]
                trans.append({"dom_texts": dt[:32],
                             "subgoal_text": f"Click result #{result_num}",
                             "action_type": ACTION_CLICK, "element_idx": idx})
                hist.append(f'click("{bid}")')
                obs, ti, done = _do_step(env, f'click("{bid}")')
            else: break
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_enter_date(env, obs, td, gf, max_steps):
    """enter-date: all spinbuttons share bid=14, fill Date element with ISO format."""
    trans, hist, success = [], [], False
    m = re.search(r'(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})', td)
    if m:
        month, day, year = m.group(1), m.group(2), m.group(3)
        if len(year) == 2: year = "20" + year
        date_iso = f"{year}-{month.zfill(2)}-{day.zfill(2)}"
    else:
        date_iso = "2019-01-01"
    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]
    idx = None
    for i, e in enumerate(els):
        if e["role"] in ("Date", "InputDate", "spinbutton"):
            idx = i; break
    if idx is None:
        for i, e in enumerate(els):
            if e.get("editable") or e["role"] in ("textbox",):
                idx = i; break
    if idx is not None:
        bid = els[idx]["bid"]
        trans.append({"dom_texts": dt[:32], "subgoal_text": f"Enter date {date_iso}",
                     "action_type": ACTION_TYPE, "element_idx": idx})
        hist.append(f'fill("{bid}", "{date_iso}")')
        obs, ti, done = _do_step(env, f'fill("{bid}", "{date_iso}")')
        if _check_success(ti): success = True
        elif obs is not None and not done:
            els = _extract_bg_elements(obs)
            dt = [e["text"] for e in els]
            for i, e in enumerate(els):
                if e["role"] == "button" and "submit" in e["name"].lower():
                    bid = els[i]["bid"]
                    trans.append({"dom_texts": dt[:32], "subgoal_text": "Submit",
                                 "action_type": ACTION_CLICK, "element_idx": i})
                    hist.append(f'click("{bid}")')
                    obs, ti, done = _do_step(env, f'click("{bid}")')
                    if _check_success(ti): success = True
                    break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_enter_time(env, obs, td, gf, max_steps):
    """enter-time: all spinbuttons share bid=14, fill InputTime with 24h format."""
    trans, hist, success = [], [], False
    m = re.search(r'(\d{1,2}):(\d{2})\s*(AM|PM)', td, re.I)
    if m:
        hour, minute, ampm = int(m.group(1)), m.group(2), m.group(3).upper()
        if ampm == "PM" and hour != 12: hour += 12
        elif ampm == "AM" and hour == 12: hour = 0
        time_24 = f"{hour:02d}:{minute}"
    else:
        m = re.search(r'(\d{1,2}):(\d{2})', td)
        time_24 = f"{int(m.group(1)):02d}:{m.group(2)}" if m else "12:00"
    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]
    idx = None
    for i, e in enumerate(els):
        if e["role"] in ("InputTime", "Time", "spinbutton"):
            idx = i; break
    if idx is None:
        for i, e in enumerate(els):
            if e.get("editable") or e["role"] in ("textbox",):
                idx = i; break
    if idx is not None:
        bid = els[idx]["bid"]
        trans.append({"dom_texts": dt[:32], "subgoal_text": f"Enter time {time_24}",
                     "action_type": ACTION_TYPE, "element_idx": idx})
        hist.append(f'fill("{bid}", "{time_24}")')
        obs, ti, done = _do_step(env, f'fill("{bid}", "{time_24}")')
        if _check_success(ti): success = True
        elif obs is not None and not done:
            els = _extract_bg_elements(obs)
            dt = [e["text"] for e in els]
            for i, e in enumerate(els):
                if e["role"] == "button" and "submit" in e["name"].lower():
                    bid = els[i]["bid"]
                    trans.append({"dom_texts": dt[:32], "subgoal_text": "Submit",
                                 "action_type": ACTION_CLICK, "element_idx": i})
                    hist.append(f'click("{bid}")')
                    obs, ti, done = _do_step(env, f'click("{bid}")')
                    if _check_success(ti): success = True
                    break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_enter_text(env, obs, td, gf, max_steps):
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1)
    if not target:
        for k in sorted(gf.keys()):
            if k.startswith("text_"): target = gf[k]; break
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
            trans.append({"dom_texts": dt[:32], "subgoal_text": f"Enter '{target}'",
                         "action_type": ACTION_TYPE, "element_idx": idx})
            hist.append(f'fill("{bid}", "{target}")')
            obs, ti, done = _do_step(env, f'fill("{bid}", "{target}")')
        else:
            idx = None
            for i, e in enumerate(els):
                if e["role"] == "button" and any(w in e["name"].lower() for w in ("submit", "ok", "done")):
                    idx = i; break
            if idx is None:
                for i, e in enumerate(els):
                    if e["role"] == "button": idx = i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": "Submit",
                         "action_type": ACTION_CLICK, "element_idx": idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_focus_text(env, obs, td, gf, max_steps):
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]
    idx = None
    if target:
        for i, e in enumerate(els):
            if e["role"] in ("textbox", "searchbox") and target in e["name"].lower():
                idx = i; break
        if idx is None:
            # v5: fuzzy match
            best_score, best_i = 0, None
            for i, e in enumerate(els):
                if e["role"] in ("textbox", "searchbox"):
                    score = _fuzzy_match_score(target, e["name"])
                    if score > best_score:
                        best_score = score; best_i = i
            if best_i is not None and best_score > 0.3: idx = best_i
    if idx is None:
        idx = _find_by_role(els, {"textbox", "searchbox"}) or 0

    bid = els[idx]["bid"]
    trans.append({"dom_texts": dt[:32], "subgoal_text": f"Focus on '{target}'",
                 "action_type": ACTION_CLICK, "element_idx": idx})
    hist.append(f'click("{bid}")')
    obs, ti, done = _do_step(env, f'click("{bid}")')
    if _check_success(ti): success = True
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_click_dialog(env, obs, td, gf, max_steps):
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
                if target in e["name"].lower() and e["role"] in ("button", "link"):
                    idx = i; break
        if idx is None:
            for i, e in enumerate(els):
                if e["role"] == "button" and any(w in e["name"].lower()
                        for w in ("ok", "close", "x", "dismiss", "yes", "no", "cancel")):
                    idx = i; break
        if idx is None:
            for i, e in enumerate(els):
                if e["role"] == "button": idx = i; break
        if idx is None: break

        bid = els[idx]["bid"]
        trans.append({"dom_texts": dt[:32], "subgoal_text": "Click dialog button",
                     "action_type": ACTION_CLICK, "element_idx": idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_click_collapsible(env, obs, td, gf, max_steps):
    """click-collapsible: click section tab (NOT submit), then click Submit button."""
    trans, hist, success = [], [], False

    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]

    # Step 1: Click the section tab (the one that's NOT Submit)
    section_idx = None
    for i, e in enumerate(els):
        if e["role"] == "tab" and "submit" not in e["name"].lower().strip():
            section_idx = i; break

    if section_idx is not None:
        bid = els[section_idx]["bid"]
        trans.append({"dom_texts": dt[:32], "subgoal_text": "Expand section",
                     "action_type": ACTION_CLICK, "element_idx": section_idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if _check_success(ti): success = True

    # Step 2: Click Submit button
    if not success and obs is not None:
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        sub_idx = None
        for i, e in enumerate(els):
            if e["role"] == "button" and "submit" in e["name"].lower():
                sub_idx = i; break
        if sub_idx is not None:
            bid = els[sub_idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": "Click Submit",
                         "action_type": ACTION_CLICK, "element_idx": sub_idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if _check_success(ti): success = True

    # Step 3: If still not success, try the " Submit" tab
    if not success and obs is not None:
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        for i, e in enumerate(els):
            if e["role"] == "tab" and "submit" in e["name"].lower().strip():
                bid = e["bid"]
                trans.append({"dom_texts": dt[:32], "subgoal_text": "Click Submit tab",
                             "action_type": ACTION_CLICK, "element_idx": i})
                hist.append(f'click("{bid}")')
                obs, ti, done = _do_step(env, f'click("{bid}")')
                if _check_success(ti): success = True
                break

    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_click_tab2(env, obs, td, gf, max_steps):
    """click-tab-2: target link hidden in tabs with empty names. Try clicking generics."""
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()
    if not target:
        return {"transitions": trans, "success": False, "n_steps": 0,
                "task_desc": td, "action_history": hist}

    els = _extract_bg_elements(obs)
    tab_bids = [e["bid"] for e in els if e["role"] == "tab"]

    for tab_round in range(min(len(tab_bids), max_steps)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        tab_idx = None
        for i, e in enumerate(els):
            if e["bid"] == tab_bids[tab_round]:
                tab_idx = i; break
        if tab_idx is None: continue
        bid = els[tab_idx]["bid"]
        trans.append({"dom_texts": dt[:32],
                     "subgoal_text": f"Switch to {els[tab_idx]['name']}",
                     "action_type": ACTION_CLICK, "element_idx": tab_idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None or done:
            if _check_success(ti): success = True
            break
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        found_idx = None
        for i, e in enumerate(els):
            if e["role"] in ("link", "generic") and target in e["name"].lower():
                found_idx = i; break
        if found_idx is not None:
            bid = els[found_idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": f"Click '{target}'",
                         "action_type": ACTION_CLICK, "element_idx": found_idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if _check_success(ti): success = True; break
        else:
            generics = [(i, e) for i, e in enumerate(els)
                       if e["role"] == "generic" and e.get("clickable", False)]
            for gi, (idx, e) in enumerate(generics):
                if gi >= 5: break
                bid = e["bid"]
                trans.append({"dom_texts": dt[:32],
                             "subgoal_text": f"Try link #{gi+1}",
                             "action_type": ACTION_CLICK, "element_idx": idx})
                hist.append(f'click("{bid}")')
                obs, ti, done = _do_step(env, f'click("{bid}")')
                if _check_success(ti): success = True; break
                if done: break
                els = _extract_bg_elements(obs)
                dt = [e["text"] for e in els]
            if success: break

    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_click_color(env, obs, td, gf, max_steps):
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]
    idx = None
    if target:
        for i, e in enumerate(els):
            if target in e["name"].lower(): idx = i; break
    if idx is None: idx = 0

    bid = els[idx]["bid"]
    trans.append({"dom_texts": dt[:32], "subgoal_text": f"Click color '{target}'",
                 "action_type": ACTION_CLICK, "element_idx": idx})
    hist.append(f'click("{bid}")')
    obs, ti, done = _do_step(env, f'click("{bid}")')
    if _check_success(ti): success = True
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_navigate_tree(env, obs, td, gf, max_steps):
    trans, hist, success = [], [], False
    target = ""
    m = re.search(r"['\"]([^'\"]+)['\"]", td)
    if m: target = m.group(1).lower()

    clicked_bids = set()  # v5: avoid clicking same node twice
    for step in range(min(max_steps, 10)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]

        idx = None
        if target:
            for i, e in enumerate(els):
                if target in e["name"].lower() and e["role"] in ("treeitem", "link", "generic"):
                    idx = i; break

        if idx is not None:
            bid = els[idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": f"Click target '{target}'",
                         "action_type": ACTION_CLICK, "element_idx": idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if obs is None: break
            if _check_success(ti): success = True; break
            if done: break
        else:
            # v5: Click unvisited tree items
            expand_idx = None
            for i, e in enumerate(els):
                if e["role"] in ("treeitem", "generic") and e.get("clickable", False):
                    if e["bid"] not in clicked_bids:
                        expand_idx = i; break
            if expand_idx is None:
                for i, e in enumerate(els):
                    if e["role"] in ("treeitem", "link", "generic") and e["bid"] not in clicked_bids:
                        expand_idx = i; break
            if expand_idx is None: break
            bid = els[expand_idx]["bid"]
            clicked_bids.add(bid)
            trans.append({"dom_texts": dt[:32], "subgoal_text": "Expand tree node",
                         "action_type": ACTION_CLICK, "element_idx": expand_idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if obs is None: break
            if _check_success(ti): success = True; break
            if done: break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_use_spinner(env, obs, td, gf, max_steps):
    trans, hist, success = [], [], False
    target_val = None
    m = re.search(r'(\d+)', td)
    if m: target_val = int(m.group(1))

    els = _extract_bg_elements(obs)
    dt = [e["text"] for e in els]

    # v5: Try direct fill first
    spinner_idx = None
    for i, e in enumerate(els):
        if e["role"] in ("spinbutton",): spinner_idx = i; break

    if spinner_idx is not None and target_val is not None:
        bid = els[spinner_idx]["bid"]
        # Try triple clear + fill
        trans.append({"dom_texts": dt[:32], "subgoal_text": f"Set spinner to {target_val}",
                     "action_type": ACTION_TYPE, "element_idx": spinner_idx})
        hist.append(f'triple_click("{bid}")')
        _do_step(env, f'triple_click("{bid}")')
        hist.append(f'fill("{bid}", "{target_val}")')
        obs, ti, done = _do_step(env, f'fill("{bid}", "{target_val}")')
        if obs and _check_success(ti): success = True
        elif obs and not done:
            # Try pressing Enter after fill
            obs, ti, done = _do_step(env, 'press("Enter")')
            if _check_success(ti): success = True
    
    # If fill didn't work, try button clicking
    if not success:
        for step in range(min(max_steps, 15)):
            els = _extract_bg_elements(obs) if obs else []
            if not els: break
            dt = [e["text"] for e in els]
            idx = None
            for i, e in enumerate(els):
                if e["role"] == "button": idx = i; break
            if idx is None: break
            bid = els[idx]["bid"]
            trans.append({"dom_texts": dt[:32], "subgoal_text": "Click spinner button",
                         "action_type": ACTION_CLICK, "element_idx": idx})
            hist.append(f'click("{bid}")')
            obs, ti, done = _do_step(env, f'click("{bid}")')
            if obs is None: break
            if _check_success(ti): success = True; break
            if done: break

    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


def _strat_fallback(env, obs, td, gf, max_steps):
    trans, hist, success = [], [], False
    for step in range(min(max_steps, 3)):
        els = _extract_bg_elements(obs)
        dt = [e["text"] for e in els]
        idx = _find_by_role(els, {"button", "link"}) or 0
        bid = els[idx]["bid"]
        trans.append({"dom_texts": dt[:32], "subgoal_text": "Click",
                     "action_type": ACTION_CLICK, "element_idx": idx})
        hist.append(f'click("{bid}")')
        obs, ti, done = _do_step(env, f'click("{bid}")')
        if obs is None: break
        if _check_success(ti): success = True; break
        if done: break
    return {"transitions": trans, "success": success, "n_steps": len(trans),
            "task_desc": td, "action_history": hist}


# ═══════════════════════════════════════════════════════════════════════════════
# PART 3: LLM-PROMPTED COLLECTION (v5 with thinking + self-reflection)
# ═══════════════════════════════════════════════════════════════════════════════

# v5: Task-specific few-shot examples for better LLM plans
TASK_EXAMPLES = {
    "social-media": """Example successful trajectory for social-media:
1. Read the social media post content
2. Find the appropriate reaction button (like, share, reply)
3. Click the target action button
Past actions: click("like_btn") -> SUCCESS""",
    
    "click-checkboxes-soft": """Example for click-checkboxes-soft:
1. Read the target word/concept from the task
2. Find checkboxes with words SIMILAR (synonyms) to the target
3. Click each matching checkbox
4. Click Submit
Past actions: click("checkbox_glad") -> click("checkbox_happy") -> click("submit") -> SUCCESS""",

    "enter-text-dynamic": """Example for enter-text-dynamic:
1. Read the text displayed on the page (NOT in the task description)
2. Type that exact text into the input field
3. Click Submit
Past actions: fill("input_1", "displayed_text") -> click("submit") -> SUCCESS""",

    "use-spinner": """Example for use-spinner:
1. Find the spinner/number input
2. Set it to the target value using fill() or increment/decrement
Past actions: fill("spinner_1", "7") -> SUCCESS""",

    "navigate-tree": """Example for navigate-tree:
1. Look for the target item in visible tree nodes
2. If not visible, click parent nodes to expand them
3. Click the target item when it appears
Past actions: click("node_1") -> click("child_3") -> click("target") -> SUCCESS""",
}


def _run_prompted_v5(task_gym_id, task_name, planner, headless, max_steps=20,
                     seed=42, prev_failure=None):
    """v5: LLM-prompted episode with thinking mode and self-reflection."""
    import gymnasium as gym

    env = gym.make(task_gym_id, headless=headless)
    obs, info = env.reset(seed=seed)

    task_desc = obs.get("goal", "Complete the task")
    goal_fields = _extract_goal_fields(task_desc)
    transitions = []
    action_history = []
    success = False
    filled_bids = set()

    # v5: Build enhanced context for planner
    extra_context = ""
    if task_name in TASK_EXAMPLES:
        extra_context += f"\n{TASK_EXAMPLES[task_name]}\n"
    if prev_failure:
        # Self-reflection: include what went wrong
        fail_acts = prev_failure.get("action_history", [])[:5]
        extra_context += (f"\nPrevious attempt FAILED after {prev_failure.get('n_steps', 0)} steps. "
                         f"Actions tried: {' -> '.join(fail_acts)}. "
                         f"Try a DIFFERENT approach.\n")

    for step in range(max_steps):
        bg_elements = _extract_bg_elements(obs)
        dom_texts = [el["text"] for el in bg_elements]
        dom_text_str = "\n".join(dom_texts[:25])

        # v5: Pass extra context to planner
        enhanced_task_desc = task_desc
        if extra_context and step == 0:
            enhanced_task_desc = task_desc + extra_context

        plan = planner.plan(
            task_desc=enhanced_task_desc,
            dom_text=dom_text_str,
            completed_waypoints=[],
            action_history=action_history[-5:],  # v5: more history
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
        if done: break

    env.close()
    return {
        "transitions": transitions,
        "success": success,
        "n_steps": len(transitions),
        "task_desc": task_desc,
        "action_history": action_history,
    }


def _run_policy_guided(task_gym_id, planner, policy, headless, max_steps=20, seed=42):
    """v5 round 2: Use trained policy to collect, with LLM fallback."""
    import gymnasium as gym
    device = next(policy.parameters()).device

    env = gym.make(task_gym_id, headless=headless)
    obs, info = env.reset(seed=seed)

    task_desc = obs.get("goal", "Complete the task")
    goal_fields = _extract_goal_fields(task_desc)
    transitions = []
    action_history = []
    success = False
    hidden = policy.init_hidden(device)
    filled_bids = set()

    for step in range(max_steps):
        bg_elements = _extract_bg_elements(obs)
        dom_texts = [el["text"] for el in bg_elements]
        dom_text_str = "\n".join(dom_texts[:20])

        # Get subgoal from planner
        plan = planner.plan(
            task_desc=task_desc, dom_text=dom_text_str,
            completed_waypoints=[], action_history=action_history[-3:],
        )

        # Use policy for action selection
        with torch.no_grad():
            out = policy.act(
                dom_texts[:32], plan.next_subgoal,
                hidden=hidden, deterministic=True,
            )
        hidden = out["new_hidden"]
        action_type = out["action_type"]
        element_idx = min(out["element_idx"], len(bg_elements) - 1)
        el = bg_elements[element_idx]
        bid = el["bid"]

        if action_type == ACTION_TYPE:
            fill_text = _get_fill_text(task_desc, el["name"],
                                       plan.skill_params.get("fill_text", ""),
                                       goal_fields, el["role"])
            bg_action = f'fill("{bid}", "{fill_text}")'
            filled_bids.add(bid)
        else:
            bg_action = f'click("{bid}")'

        transitions.append({
            "dom_texts": dom_texts[:32],
            "subgoal_text": plan.next_subgoal,
            "action_type": action_type,
            "element_idx": element_idx,
        })
        action_history.append(bg_action[:60])

        try:
            next_obs, _, terminated, truncated, step_info = env.step(bg_action)
        except Exception:
            break

        task_info = step_info.get("task_info", {})
        done = terminated or truncated or bool(task_info.get("DONE_GLOBAL", False))
        success = bool(task_info.get("DONE_GLOBAL", False) and
                       task_info.get("REWARD_GLOBAL", 0) > 0)
        obs = next_obs
        if done: break

    env.close()
    return {
        "transitions": transitions,
        "success": success,
        "n_steps": len(transitions),
        "task_desc": task_desc,
        "action_history": action_history,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PART 4: ADVANCED SFT TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def sft_executor(args):
    """v5: Advanced SFT with focal loss, task-balancing, augmentation, early stopping."""
    from webagent_rl_plus.executor.policy import ExecutorPolicy

    demos_path = args.demos_path or "outputs/demos_v5.json"
    print(f"\n=== SFT TRAINING v5: loading demos from {demos_path} ===")

    with open(demos_path) as f:
        data = json.load(f)
    demos = data["demos"]
    print(f"Loaded {len(demos)} successful episodes")

    if len(demos) < 5:
        print("Not enough demos for SFT. Collect more episodes.")
        return

    # ── Step 1: Extract transitions with per-episode weighting ───────────────
    all_transitions = []
    task_transitions = defaultdict(list)  # v5: group by task

    for demo in demos:
        n_steps = max(1, demo["n_steps"])
        weight = 1.0 / n_steps  # Shorter episodes = higher weight per step
        task_name = _infer_task_name(demo.get("task_desc", ""))
        for t in demo["transitions"]:
            t["sft_weight"] = weight
            t["task_name"] = task_name
            all_transitions.append(t)
            task_transitions[task_name].append(t)

    # ── Step 2: TASK-BALANCED sampling ───────────────────────────────────────
    # Ensure every task is equally represented
    print(f"\nTask distribution before balancing:")
    for task, trans in sorted(task_transitions.items(), key=lambda x: -len(x[1])):
        print(f"  {task}: {len(trans)} transitions")

    if len(task_transitions) > 1:
        max_per_task = max(len(v) for v in task_transitions.values())
        target_per_task = min(max_per_task, 200)  # Cap to prevent extreme upsampling

        balanced = []
        for task, trans in task_transitions.items():
            if len(trans) >= target_per_task:
                balanced.extend(random.sample(trans, target_per_task))
            else:
                # Upsample with augmentation
                balanced.extend(trans)
                n_extra = target_per_task - len(trans)
                augmented = [_augment_transition(t) for t in random.choices(trans, k=n_extra)]
                balanced.extend(augmented)
        all_transitions = balanced

    # ── Step 3: Action-type balancing on top of task balancing ────────────────
    act_dist = Counter(t["action_type"] for t in all_transitions)
    type_names = {0: "CLICK", 1: "TYPE", 2: "SCROLL", 3: "SELECT"}
    print(f"\nAction type distribution:")
    for at in sorted(act_dist):
        print(f"  {type_names.get(at, at)}: {act_dist[at]}")

    if act_dist:
        mx = max(act_dist.values())
        for at, cnt in act_dist.items():
            if cnt < mx // 3:
                samples = [t for t in all_transitions if t["action_type"] == at]
                n_extra = min(mx // 3 - cnt, len(samples) * 4)
                augmented = [_augment_transition(t) for t in random.choices(samples, k=n_extra)]
                all_transitions.extend(augmented)
                print(f"  Upsampled {type_names.get(at, at)}: {cnt} -> {cnt + n_extra}")

    print(f"\nFinal training set: {len(all_transitions)} transitions")

    # ── Step 4: Train/Val split ──────────────────────────────────────────────
    random.shuffle(all_transitions)
    val_size = max(16, len(all_transitions) // 10)
    val_set = all_transitions[:val_size]
    train_set = all_transitions[val_size:]
    print(f"Train: {len(train_set)}, Val: {len(val_set)}")

    # ── Step 5: Build model ──────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_mode = args.encoder_mode or "deberta"
    policy = ExecutorPolicy(
        hidden_dim=args.hidden_dim,
        n_action_types=4,
        encoder_mode=encoder_mode,
    ).to(device)

    n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Model: {n_params:,} trainable parameters, encoder={encoder_mode}")

    # ── Step 6: Optimizer with warmup + cosine decay ─────────────────────────
    n_epochs = args.epochs
    batch_size = 16  # v5: smaller batch for more updates
    grad_accum = 2   # v5: effective batch = 32
    steps_per_epoch = max(1, len(train_set) // batch_size)
    total_steps = steps_per_epoch * n_epochs
    warmup_steps = min(steps_per_epoch * 2, total_steps // 5)  # 2 epochs warmup

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.sft_lr,
        weight_decay=0.01,
    )

    # Warmup + cosine
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ── Step 7: Training loop with focal loss + early stopping ───────────────
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    best_state = None
    focal_gamma = 2.0  # v5: focal loss gamma

    for epoch in range(n_epochs):
        # Train
        policy.train()
        random.shuffle(train_set)
        total_loss = 0.0
        total_type_correct = 0
        total_elem_correct = 0
        n_samples = 0
        n_batches = 0
        optimizer.zero_grad()

        for i in range(0, len(train_set), batch_size):
            batch = train_set[i:i + batch_size]
            batch_loss = torch.tensor(0.0, device=device, requires_grad=True)

            for t in batch:
                dom_texts = t["dom_texts"][:32]
                subgoal = t["subgoal_text"]
                target_type = t["action_type"]
                target_elem = min(t["element_idx"], len(dom_texts) - 1)

                if not dom_texts: continue

                out = policy.forward(dom_texts, subgoal)

                # v5: Focal loss for action type
                type_target = torch.tensor(target_type, device=device)
                type_logits = out["action_type_logits"].unsqueeze(0)
                type_probs = F.softmax(type_logits, dim=-1)
                type_ce = F.cross_entropy(type_logits, type_target.unsqueeze(0), reduction='none')
                pt = type_probs[0, target_type]
                type_loss = ((1 - pt) ** focal_gamma) * type_ce

                # v5: Focal loss for element pointer
                elem_target = torch.tensor(target_elem, device=device)
                if out["element_logits"].numel() > 1:
                    elem_logits = out["element_logits"].unsqueeze(0)
                    elem_probs = F.softmax(elem_logits, dim=-1)
                    elem_ce = F.cross_entropy(elem_logits, elem_target.unsqueeze(0), reduction='none')
                    pe = elem_probs[0, target_elem]
                    elem_loss = ((1 - pe) ** focal_gamma) * elem_ce
                else:
                    elem_loss = torch.tensor(0.0, device=device)

                # v5: Weight type vs elem (elem is harder, give it more weight)
                sample_loss = type_loss.squeeze() + 1.5 * elem_loss.squeeze()
                batch_loss = batch_loss + sample_loss * t.get("sft_weight", 1.0)

                pred_type = out["action_type_logits"].argmax().item()
                pred_elem = out["element_logits"].argmax().item()
                total_type_correct += int(pred_type == target_type)
                total_elem_correct += int(pred_elem == target_elem)
                n_samples += 1

            batch_loss = batch_loss / max(len(batch), 1)

            # v5: Gradient accumulation
            (batch_loss / grad_accum).backward()
            if (i // batch_size + 1) % grad_accum == 0 or i + batch_size >= len(train_set):
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

            total_loss += batch_loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        type_acc = total_type_correct / max(n_samples, 1) * 100
        elem_acc = total_elem_correct / max(n_samples, 1) * 100

        # Validation
        policy.eval()
        val_loss = 0.0
        val_type_correct = 0
        val_elem_correct = 0
        val_n = 0

        with torch.no_grad():
            for t in val_set:
                dom_texts = t["dom_texts"][:32]
                if not dom_texts: continue
                out = policy.forward(dom_texts, t["subgoal_text"])

                type_target = torch.tensor(t["action_type"], device=device)
                elem_target = torch.tensor(min(t["element_idx"], len(dom_texts) - 1), device=device)

                tl = F.cross_entropy(out["action_type_logits"].unsqueeze(0),
                                     type_target.unsqueeze(0))
                if out["element_logits"].numel() > 1:
                    el = F.cross_entropy(out["element_logits"].unsqueeze(0),
                                         elem_target.unsqueeze(0))
                else:
                    el = torch.tensor(0.0, device=device)

                val_loss += (tl + el).item()
                val_type_correct += int(out["action_type_logits"].argmax().item() == t["action_type"])
                val_elem_correct += int(out["element_logits"].argmax().item() == min(t["element_idx"], len(dom_texts) - 1))
                val_n += 1

        avg_val_loss = val_loss / max(val_n, 1)
        val_type_acc = val_type_correct / max(val_n, 1) * 100
        val_elem_acc = val_elem_correct / max(val_n, 1) * 100
        cur_lr = scheduler.get_last_lr()[0]

        print(f"  Epoch {epoch+1}/{n_epochs}: "
              f"train_loss={avg_loss:.4f} type={type_acc:.1f}% elem={elem_acc:.1f}% | "
              f"val_loss={avg_val_loss:.4f} type={val_type_acc:.1f}% elem={val_elem_acc:.1f}% | "
              f"lr={cur_lr:.2e}")

        # v5: Early stopping
        if avg_val_loss < best_val_loss - 0.001:
            best_val_loss = avg_val_loss
            best_state = copy.deepcopy(policy.state_dict())
            patience_counter = 0
            print(f"    ★ New best val_loss={best_val_loss:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience and epoch >= 10:
                print(f"    Early stopping at epoch {epoch+1} (patience={patience})")
                break

    # Restore best model
    if best_state is not None:
        policy.load_state_dict(best_state)
        print(f"\nRestored best model (val_loss={best_val_loss:.4f})")

    ckpt_path = args.ckpt_path or "outputs/sft_v5.pt"
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    torch.save(policy.state_dict(), ckpt_path)
    print(f"\n=== SFT v5 DONE. Checkpoint saved to: {ckpt_path} ===")


# ═══════════════════════════════════════════════════════════════════════════════
# PART 5: DATA AUGMENTATION
# ═══════════════════════════════════════════════════════════════════════════════

def _augment_transition(t):
    """Create an augmented copy of a transition."""
    aug = copy.deepcopy(t)

    # 1. Permute element order (changes element_idx mapping)
    dom_texts = aug["dom_texts"]
    if len(dom_texts) > 2:
        target_idx = aug["element_idx"]
        target_text = dom_texts[target_idx] if target_idx < len(dom_texts) else dom_texts[0]

        # Random permutation keeping target in the list
        other_indices = [i for i in range(len(dom_texts)) if i != target_idx]
        random.shuffle(other_indices)
        new_order = other_indices[:target_idx] + [target_idx] + other_indices[target_idx:]
        new_order = new_order[:len(dom_texts)]

        new_dom = [dom_texts[i] for i in new_order if i < len(dom_texts)]
        # Find new index of target
        try:
            new_idx = new_dom.index(target_text)
        except ValueError:
            new_idx = 0
        aug["dom_texts"] = new_dom
        aug["element_idx"] = new_idx

    # 2. Slightly perturb subgoal text (add/remove filler words)
    subgoal = aug["subgoal_text"]
    if random.random() < 0.3:
        prefixes = ["Now ", "Next, ", "Then ", ""]
        subgoal = random.choice(prefixes) + subgoal.lstrip("Now ").lstrip("Next, ").lstrip("Then ")
        aug["subgoal_text"] = subgoal

    return aug


def _infer_task_name(task_desc):
    """Infer task name from task description.
    
    v5.3: Comprehensive patterns — covers all 28 MiniWob tasks.
    Previous version missed ~40% of transitions as "unknown".
    """
    td = task_desc.lower()
    
    # Order matters: more specific patterns first
    if "log in" in td or "login" in td or ("username" in td and "password" in td):
        return "login-user"
    if "similar" in td and ("select" in td or "check" in td or "click" in td):
        return "click-checkboxes-soft"
    if ("select" in td or "check" in td) and ("checkbox" in td or ("and click" in td and "submit" in td)):
        return "click-checkboxes"
    if "book" in td and "flight" in td: return "book-flight"
    if "buy" in td and "ticket" in td: return "buy-ticket"
    if "choose" in td and "date" in td: return "choose-date"
    if "email" in td or "inbox" in td: return "email-inbox"
    if "social" in td or "media" in td: return "social-media"
    if "search" in td and ("engine" in td or "find" in td or "query" in td):
        return "search-engine"
    if "navigate" in td or "tree" in td: return "navigate-tree"
    if "spinner" in td or "increment" in td or "decrement" in td: return "use-spinner"
    if "collapsible" in td or ("expand" in td and "section" in td): return "click-collapsible"
    # enter-text-dynamic: often says "Type the text" or "Enter the text shown"
    if ("type" in td or "enter" in td) and ("shown" in td or "displayed" in td or "dynamic" in td):
        return "enter-text-dynamic"
    if ("enter" in td or "type" in td) and "date" in td: return "enter-date"
    if ("enter" in td or "type" in td or "set" in td) and "time" in td: return "enter-time"
    if "focus" in td and ("text" in td or "input" in td or "area" in td):
        return "focus-text"
    if ("enter" in td or "type" in td or "fill" in td) and ("text" in td or "input" in td or "field" in td):
        return "enter-text"
    if "color" in td: return "click-color"
    if "dialog" in td or "close" in td and "popup" in td: return "click-dialog"
    if "option" in td or "select" in td and "radio" in td: return "click-option"
    if "tab" in td and ("switch" in td or "page" in td or "2" in td):
        return "click-tab-2"
    if "tab" in td: return "click-tab"
    if "widget" in td: return "click-widget"
    if "link" in td: return "click-link"
    # Button sequence: "Click button X then button Y" or "buttons in order"
    if "button" in td and ("sequence" in td or "then" in td or "order" in td or "first" in td):
        return "click-button-sequence"
    if "button" in td or "click" in td: return "click-button"
    
    # Fallback: try to match against task names directly
    for task in ALL_TASKS:
        if task.replace("-", " ") in td or task.replace("-", "") in td.replace(" ", ""):
            return task
    
    return "unknown"


# ═══════════════════════════════════════════════════════════════════════════════
# PART 6: HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _smart_action(plan, elements, task_desc, goal_fields, filled_bids):
    """Same as v4 but with better fill_text extraction."""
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
                element_idx = i; el = e; bid = e["bid"]; action_type = ACTION_TYPE; break

    if action_type == ACTION_TYPE:
        fill_text = _get_fill_text(task_desc, name, fill_text_from_planner, goal_fields, role)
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
            if el["bid"] == target_bid: return i

    for i, el in enumerate(elements):
        score = 0
        role = el.get("role", "")
        name = el.get("name", "").lower()

        quoted = re.findall(r"['\"]([^'\"]+)['\"]", subgoal)
        for q in quoted:
            if q.lower() in name: score += 10
            elif name and name in q.lower(): score += 5

        for word in subgoal_lower.split():
            if len(word) > 2 and word in name: score += 3

        if role in ("button", "link", "textbox", "combobox", "checkbox", "tab"):
            score += 1

        if score > best_score:
            best_score = score; best_idx = i

    return best_idx


def _get_fill_text(task_desc, element_name, planner_fill_text, goal_fields, role):
    if planner_fill_text and planner_fill_text not in ("", "test", "null", "None"):
        return planner_fill_text
    el_lower = element_name.lower()
    if goal_fields:
        for key, val in goal_fields.items():
            if key in el_lower or el_lower in key: return val
        if "password" in el_lower or "pass" in el_lower:
            for key in ("password", "pass"):
                if key in goal_fields: return goal_fields[key]
        if any(k in el_lower for k in ("user", "login", "email")):
            for key in ("username", "user", "login", "email"):
                if key in goal_fields: return goal_fields[key]
        if "date" in el_lower:
            for key, val in goal_fields.items():
                if "date" in key: return val
        if "time" in el_lower:
            for key, val in goal_fields.items():
                if "time" in key: return val
        for key in sorted(goal_fields.keys()):
            if key.startswith("text_"): return goal_fields[key]
        if goal_fields: return list(goal_fields.values())[0]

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
        if not bid: continue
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
        if name: text_parts.append(f'"{name}"')
        text_parts.append(f"(bid={bid})")
        if props.get("editable"): text_parts.append("[editable]")
        text = " ".join(text_parts)

        elements.append({
            "bid": bid, "role": role, "name": name, "text": text,
            "clickable": clickable, "editable": "editable" in props,
        })
        if len(elements) >= max_elements: break

    return elements or [{"bid": "0", "role": "generic", "name": "", "text": "[empty]",
                         "clickable": False, "editable": False}]


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Collect demos and SFT executor v5")
    parser.add_argument("--phase", choices=["collect", "sft", "both"], default="both")
    parser.add_argument("--round", type=int, default=1,
                        help="Collection round (2+ uses policy-guided collection)")
    parser.add_argument("--n_episodes", type=int, default=80,
                        help="Episodes per task for collection")
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--model_name", default="/models/Qwen3-8B")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--demos_path", default="outputs/demos_v5.json")
    parser.add_argument("--ckpt_path", default="outputs/sft_v5.pt")
    parser.add_argument("--policy_ckpt", default="",
                        help="Policy checkpoint for round 2+ collection")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--sft_lr", type=float, default=5e-5)  # v5: higher LR with warmup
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
