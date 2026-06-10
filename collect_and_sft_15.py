#!/usr/bin/env python3
"""collect_and_sft.py v2 — FIXED action_type detection.

v1 bug: _planner_to_action used subgoal text to determine action_type.
  Qwen3 generates subgoals like "Focus onto the text box" (no "type"/"fill"
  keywords) → ALL 373 demos were CLICK. 0% SR on enter-text, login-user, etc.

v2 fix: TWO-PASS approach:
  Pass 1 — LLM decides WHICH element to interact with (via subgoal + bid matching)
  Pass 2 — Element ROLE determines action_type:
     textbox/searchbox/combobox/spinbutton → TYPE (fill)
     option/tab/radio/checkbox → SELECT (click)
     everything else → CLICK

Usage:
    python collect_and_sft.py --phase both --n_episodes 30 --epochs 5
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

# ── Task pool (same as train_miniwob.py) ──────────────────────────────────────
TASKS_EASY = [
    "click-button", "click-checkboxes", "click-dialog", "click-link",
    "click-option", "click-tab", "click-widget", "focus-text",
    "use-autocomplete", "click-color",
]
TASKS_MEDIUM = [
    "click-button-sequence", "email-inbox", "enter-date", "enter-text",
    "enter-time", "login-user", "navigate-tree", "search-engine",
    "social-media", "use-spinner",
]
TASKS_HARD = [
    "book-flight", "choose-date", "click-pie", "copy-paste",
    "grid-coordinate", "multi-orderings", "resize-textarea", "terminal",
]
ALL_TASKS = TASKS_EASY + TASKS_MEDIUM + TASKS_HARD

# Action type constants
ACTION_CLICK  = 0
ACTION_TYPE   = 1
ACTION_SCROLL = 2
ACTION_SELECT = 3


def collect_demos(args):
    """Phase 1: Collect demonstrations using Qwen3 as prompted agent."""
    import gymnasium as gym
    import browsergym.miniwob  # noqa: F401
    from webagent_rl_plus.planner.llm_planner import build_planner

    print(f"=== COLLECTING DEMOS v2: {args.n_episodes} episodes/task, {len(ALL_TASKS)} tasks ===")

    llm_config = {
        "model_name": args.model_name,
        "attn_implementation": "eager",
        "max_new_tokens": 128,
        "prompt_cache_size": 64,
    }
    planner = build_planner(llm_config, use_llm=True)

    demos = []
    stats = {"total": 0, "success": 0, "by_task": {}}

    for task_name in ALL_TASKS:
        task_gym_id = f"browsergym/miniwob.{task_name}"
        # Check task exists in registry
        if task_gym_id not in gym.envs.registry:
            print(f"\n--- Task: {task_name} --- SKIPPED (not in registry)")
            stats["by_task"][task_name] = {"total": 0, "success": 0, "sr": 0.0}
            continue

        task_demos = []
        task_success = 0
        # More episodes for hard tasks
        n_eps = args.n_episodes * 2 if task_name in TASKS_HARD else args.n_episodes

        print(f"\n--- Task: {task_name} ({n_eps} episodes) ---")

        for ep in range(n_eps):
            try:
                result = _run_prompted_episode(
                    task_gym_id, planner, args.headless,
                    max_steps=args.max_steps, seed=ep,
                )
                stats["total"] += 1

                if result["success"]:
                    task_success += 1
                    task_demos.append(result)
                    if task_success <= 5:  # Print first 5 successes
                        act_types = [t["action_type"] for t in result["transitions"]]
                        type_names = {0: "CLK", 1: "TYP", 2: "SCR", 3: "SEL"}
                        act_str = ",".join(type_names.get(a, "?") for a in act_types)
                        print(f"  ep {ep}: SUCCESS ({result['n_steps']} steps, actions: {act_str})")
                else:
                    if ep < 3:
                        print(f"  ep {ep}: fail ({result['n_steps']} steps)")

            except Exception as e:
                if ep < 3:
                    print(f"  ep {ep}: ERROR {e}")

        stats["success"] += task_success
        stats["by_task"][task_name] = {
            "total": n_eps,
            "success": task_success,
            "sr": task_success / max(1, n_eps) * 100,
        }
        # Best-of-N: keep only the shortest successful trajectories (max 10 per task)
        task_demos.sort(key=lambda d: d["n_steps"])
        best_demos = task_demos[:10]
        demos.extend(best_demos)
        print(f"  -> {task_name}: {task_success}/{n_eps} = "
              f"{task_success/max(1,n_eps)*100:.0f}% (kept {len(best_demos)} best)")

    # Save demos
    demos_path = args.demos_path or "outputs/demos.json"
    os.makedirs(os.path.dirname(demos_path) or ".", exist_ok=True)
    with open(demos_path, "w") as f:
        json.dump({"demos": demos, "stats": stats}, f, indent=2)

    # Print action type distribution
    act_dist = {0: 0, 1: 0, 2: 0, 3: 0}
    for d in demos:
        for t in d["transitions"]:
            act_dist[t["action_type"]] = act_dist.get(t["action_type"], 0) + 1
    type_names = {0: "CLICK", 1: "TYPE", 2: "SCROLL", 3: "SELECT"}
    print(f"\n=== COLLECTION DONE ===")
    print(f"Total: {stats['success']}/{stats['total']} successful episodes")
    print(f"Action type distribution:")
    for at in sorted(act_dist):
        print(f"  {type_names.get(at, at)}: {act_dist[at]}")
    print(f"Demos saved to: {demos_path}")
    print(f"\nPer-task SR:")
    for task, s in sorted(stats["by_task"].items(), key=lambda x: -x[1]["sr"]):
        print(f"  {task}: {s['sr']:.0f}% ({s['success']}/{s['total']})")

    return demos_path


def _run_prompted_episode(task_gym_id, planner, headless, max_steps=20, seed=42):
    """Run one episode with LLM planner + role-based action_type."""
    import gymnasium as gym

    env = gym.make(task_gym_id, headless=headless)
    obs, info = env.reset(seed=seed)

    task_desc = obs.get("goal", "Complete the task")
    goal_fields = _extract_goal_fields(task_desc)
    transitions = []
    action_history = []
    success = False
    filled_bids = set()  # Track which textboxes we already filled

    for step in range(max_steps):
        bg_elements = _extract_bg_elements_for_demo(obs)
        dom_texts = [el["text"] for el in bg_elements]
        dom_text_str = "\n".join(dom_texts[:20])

        # Ask planner for subgoal
        plan = planner.plan(
            task_desc=task_desc,
            dom_text=dom_text_str,
            completed_waypoints=[],
            action_history=action_history[-3:],
        )

        # v2 FIX: Determine action from ELEMENT ROLE, not subgoal text
        element_idx, action_type, bg_action = _smart_action(
            plan, bg_elements, task_desc, goal_fields, filled_bids
        )

        # Track filled textboxes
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
    """
    v2 core logic: determine action from element ROLE, not subgoal text.

    1. Find best matching element (from planner subgoal + bid matching)
    2. Determine action_type from element role:
       - textbox/searchbox/combobox/spinbutton that hasn't been filled -> TYPE
       - option/tab/radio/checkbox/menuitem -> SELECT (-> click in BrowserGym)
       - button/link/everything else -> CLICK
    3. For TYPE: extract fill_text from task_desc/goal_fields
    """
    subgoal = plan.next_subgoal
    subgoal_lower = subgoal.lower()
    skill = plan.skill
    fill_text_from_planner = plan.skill_params.get("fill_text", "")

    # -- Step 1: Find best element --
    element_idx = _find_best_element(subgoal, elements)
    el = elements[element_idx]
    bid = el["bid"]
    role = el.get("role", "")
    name = el.get("name", "")
    editable = el.get("editable", False)

    # -- Step 2: Determine action_type from ROLE --
    TYPEABLE_ROLES = {"textbox", "searchbox", "combobox", "spinbutton"}
    SELECT_ROLES = {"option", "tab", "radio", "checkbox", "menuitem",
                    "menuitemcheckbox", "menuitemradio", "treeitem"}

    if (role in TYPEABLE_ROLES or editable) and bid not in filled_bids:
        # Check: does the task actually need text input?
        task_needs_input = _task_needs_text_input(task_desc, goal_fields)
        if task_needs_input:
            action_type = ACTION_TYPE
        elif skill in ("fill_form", "search") or any(w in subgoal_lower for w in
                ("type", "fill", "enter", "input", "write", "set")):
            action_type = ACTION_TYPE
        else:
            # Element is editable but task doesn't seem to need text -> CLICK (focus)
            action_type = ACTION_CLICK
    elif role in SELECT_ROLES:
        action_type = ACTION_SELECT
    else:
        action_type = ACTION_CLICK

    # -- Override: planner explicitly says to type/fill but we chose CLICK --
    if skill in ("fill_form", "search") and action_type == ACTION_CLICK:
        # Find nearest textbox instead
        for i, e in enumerate(elements):
            if e["role"] in TYPEABLE_ROLES and e["bid"] not in filled_bids:
                element_idx = i
                el = e
                bid = e["bid"]
                action_type = ACTION_TYPE
                break

    # -- Step 3: Build BrowserGym action string --
    if action_type == ACTION_TYPE:
        fill_text = _get_fill_text(
            task_desc, name, fill_text_from_planner, goal_fields, role
        )
        bg_action = f'fill("{bid}", "{fill_text}")'
    elif action_type == ACTION_SCROLL:
        bg_action = "scroll(0, 300)"
    else:
        # CLICK and SELECT both map to click() in BrowserGym
        bg_action = f'click("{bid}")'

    return element_idx, action_type, bg_action


def _task_needs_text_input(task_desc, goal_fields):
    """Heuristic: does this task require text input?"""
    td = task_desc.lower()
    # Explicit text-input tasks
    if any(w in td for w in ("enter", "type", "fill", "input", "search for",
                              "log in", "login", "username", "password",
                              "book a flight", "email")):
        return True
    # Has quoted text that needs to be entered
    if goal_fields and any(k.startswith("text_") for k in goal_fields):
        return True
    if re.findall(r"['\"]([^'\"]+)['\"]", task_desc):
        # Quoted text exists — but is it a target to enter or to click?
        # If task says "click on X" where X is quoted, it's click not type
        if "click" in td and "enter" not in td and "type" not in td:
            return False
        return True
    return False


def _find_best_element(subgoal, elements):
    """Find element best matching the subgoal text."""
    subgoal_lower = subgoal.lower()
    best_idx = 0
    best_score = -1

    # Try to extract bid from subgoal (e.g., "Click button with bid 13")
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

        # Match quoted text from subgoal
        quoted = re.findall(r"['\"]([^'\"]+)['\"]", subgoal)
        for q in quoted:
            if q.lower() in name:
                score += 10
            elif name and name in q.lower():
                score += 5

        # Match by subgoal keywords
        for word in subgoal_lower.split():
            if len(word) > 2 and word in name:
                score += 3

        # Prefer interactive elements
        if role in ("button", "link", "textbox", "combobox", "checkbox", "tab"):
            score += 1

        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx


def _get_fill_text(task_desc, element_name, planner_fill_text, goal_fields, role):
    """Get text to type into an element. Same logic as train_miniwob.py."""
    # Priority 1: planner's explicit fill_text
    if planner_fill_text and planner_fill_text not in ("", "test", "null", "None"):
        return planner_fill_text

    el_lower = element_name.lower()

    # Priority 2: goal_fields matching
    if goal_fields:
        # Direct key match
        for key, val in goal_fields.items():
            if key in el_lower or el_lower in key:
                return val
        # Password field
        if "password" in el_lower or "pass" in el_lower:
            for key in ("password", "pass"):
                if key in goal_fields:
                    return goal_fields[key]
        # Username field
        if any(k in el_lower for k in ("user", "login", "email")):
            for key in ("username", "user", "login", "email"):
                if key in goal_fields:
                    return goal_fields[key]
        # Date field
        if "date" in el_lower:
            for key, val in goal_fields.items():
                if "date" in key:
                    return val
        # Time field
        if "time" in el_lower:
            for key, val in goal_fields.items():
                if "time" in key:
                    return val
        # First text field
        for key in sorted(goal_fields.keys()):
            if key.startswith("text_"):
                return goal_fields[key]
        # Any field
        if goal_fields:
            return list(goal_fields.values())[0]

    # Priority 3: regex from task_desc
    task_lower = task_desc.lower()
    if "password" in el_lower:
        m = re.search(r"password\s*[:\s]*['\"]([^'\"]+)['\"]", task_lower)
        if m:
            return m.group(1)
    if any(k in el_lower for k in ("user", "login", "email")):
        m = re.search(r"(?:username|user|login|email)\s*[:\s]*['\"]([^'\"]+)['\"]", task_lower)
        if m:
            return m.group(1)
    # Date pattern
    m = re.search(r'(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})', task_desc)
    if m:
        return m.group(1)
    # Time pattern
    m = re.search(r'(\d{1,2}:\d{2})', task_desc)
    if m:
        return m.group(1)
    # Quoted text
    matches = re.findall(r"['\"]([^'\"]+)['\"]", task_desc)
    if matches:
        return matches[0]

    # Priority 4: fallback
    words = task_desc.strip().split()
    return words[-1] if words else "test"


def _extract_goal_fields(goal):
    """Extract key-value fields from MiniWob++ goal text."""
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


def _extract_bg_elements_for_demo(obs, max_elements=64):
    """Same AXTree extraction as train_miniwob.py v5+."""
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


def sft_executor(args):
    """Phase 2: SFT the executor on collected demonstrations."""
    from webagent_rl_plus.executor.policy import ExecutorPolicy

    demos_path = args.demos_path or "outputs/demos.json"
    print(f"=== SFT TRAINING: loading demos from {demos_path} ===")

    with open(demos_path) as f:
        data = json.load(f)

    demos = data["demos"]
    print(f"Loaded {len(demos)} successful episodes")

    # Flatten transitions with trajectory-level weights
    all_transitions = []
    for demo in demos:
        n_steps = max(1, demo["n_steps"])
        weight = 1.0 / n_steps  # Shorter trajectories = higher weight per step
        for t in demo["transitions"]:
            t["sft_weight"] = weight
            all_transitions.append(t)

    # Upsample rare action types (TYPE, SELECT) for balanced training
    act_counts = {}
    for t in all_transitions:
        at = t["action_type"]
        act_counts[at] = act_counts.get(at, 0) + 1
    
    type_names = {0: "CLICK", 1: "TYPE", 2: "SCROLL", 3: "SELECT"}
    if act_counts:
        max_count = max(act_counts.values())
        upsampled = list(all_transitions)  # start with all
        for at, count in act_counts.items():
            if count < max_count // 2:  # Upsample if <50% of max
                at_samples = [t for t in all_transitions if t["action_type"] == at]
                n_extra = min(max_count // 2 - count, len(at_samples) * 3)
                upsampled.extend(random.choices(at_samples, k=n_extra))
                print(f"  Upsampled {type_names.get(at, at)}: {count} -> {count + n_extra}")
        all_transitions = upsampled

    # Print action type distribution
    act_dist = {}
    for t in all_transitions:
        at = t["action_type"]
        act_dist[at] = act_dist.get(at, 0) + 1
    type_names = {0: "CLICK", 1: "TYPE", 2: "SCROLL", 3: "SELECT"}
    print(f"Total transitions: {len(all_transitions)}")
    print(f"Action type distribution:")
    for at in sorted(act_dist):
        print(f"  {type_names.get(at, at)}: {act_dist[at]}")

    if len(all_transitions) < 10:
        print("Not enough demos for SFT. Collect more episodes.")
        return

    # Build policy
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

    # Cosine LR scheduler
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

                # Cross-entropy loss on action type
                type_target = torch.tensor(target_type, device=device)
                type_loss = torch.nn.functional.cross_entropy(
                    out["action_type_logits"].unsqueeze(0), type_target.unsqueeze(0)
                )

                # Cross-entropy loss on element index
                elem_target = torch.tensor(target_elem, device=device)
                if out["element_logits"].numel() > 1:
                    elem_loss = torch.nn.functional.cross_entropy(
                        out["element_logits"].unsqueeze(0), elem_target.unsqueeze(0)
                    )
                else:
                    elem_loss = torch.tensor(0.0, device=device)

                batch_loss = batch_loss + (type_loss + elem_loss) * t.get("sft_weight", 1.0)

                # Track accuracy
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

    # Save checkpoint
    ckpt_path = args.ckpt_path or "outputs/sft_executor.pt"
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    torch.save(policy.state_dict(), ckpt_path)
    print(f"\n=== SFT DONE. Checkpoint saved to: {ckpt_path} ===")
    print(f"Use with PPO: add 'sft_checkpoint={ckpt_path}' to config")


def main():
    parser = argparse.ArgumentParser(description="Collect demos and SFT executor v2")
    parser.add_argument("--phase", choices=["collect", "sft", "both"], default="both")
    parser.add_argument("--n_episodes", type=int, default=50,
                        help="Episodes per task (doubled for hard tasks)")
    parser.add_argument("--max_steps", type=int, default=20,
                        help="Max steps per episode")
    parser.add_argument("--model_name", default="/models/Qwen3-8B",
                        help="LLM model path")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--demos_path", default="outputs/demos_v3.json")
    parser.add_argument("--ckpt_path", default="outputs/sft_v14.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--sft_lr", type=float, default=3e-5)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--encoder_mode", default="simple")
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
