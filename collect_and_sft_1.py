#!/usr/bin/env python3
"""collect_and_sft.py — Collect demos with Qwen3 prompted agent, then SFT executor.

Usage:
    python collect_and_sft.py --phase collect --n_episodes 50
    python collect_and_sft.py --phase sft --demos_path demos.json --epochs 3
    python collect_and_sft.py --phase both --n_episodes 50 --epochs 3

The script:
  1. COLLECT: Runs Qwen3-8B as a zero-shot prompted agent on each task
     (no RL, just LLM inference). Saves successful trajectories.
  2. SFT: Trains the executor (Transformer policy) on collected demos
     via behavioral cloning (cross-entropy on action_type + element_idx).
  3. Saves the pre-trained executor checkpoint for PPO to resume from.
"""

import argparse
import json
import os
import random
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


def collect_demos(args):
    """Phase 1: Collect demonstrations using Qwen3 as prompted agent."""
    import gymnasium as gym
    import browsergym.miniwob  # noqa: F401

    from webagent_rl_plus.planner.llm_planner import build_planner

    print(f"=== COLLECTING DEMOS: {args.n_episodes} episodes/task, {len(ALL_TASKS)} tasks ===")

    # Build planner (Qwen3-8B)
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
        task_demos = []
        task_success = 0

        print(f"\n--- Task: {task_name} ---")

        for ep in range(args.n_episodes):
            try:
                result = _run_prompted_episode(
                    task_gym_id, planner, args.headless,
                    max_steps=args.max_steps, seed=ep,
                )
                stats["total"] += 1

                if result["success"]:
                    task_success += 1
                    task_demos.append(result)
                    print(f"  ep {ep}: SUCCESS ({result['n_steps']} steps)")
                else:
                    if ep < 3:  # Only print first few failures
                        print(f"  ep {ep}: fail ({result['n_steps']} steps)")

            except Exception as e:
                print(f"  ep {ep}: ERROR {e}")

        stats["success"] += task_success
        stats["by_task"][task_name] = {
            "total": args.n_episodes,
            "success": task_success,
            "sr": task_success / max(1, args.n_episodes) * 100,
        }
        demos.extend(task_demos)
        print(f"  → {task_name}: {task_success}/{args.n_episodes} = {task_success/max(1,args.n_episodes)*100:.0f}%")

    # Save demos
    demos_path = args.demos_path or "outputs/demos.json"
    os.makedirs(os.path.dirname(demos_path) or ".", exist_ok=True)
    with open(demos_path, "w") as f:
        json.dump({"demos": demos, "stats": stats}, f, indent=2)

    print(f"\n=== COLLECTION DONE ===")
    print(f"Total: {stats['success']}/{stats['total']} successful episodes")
    print(f"Demos saved to: {demos_path}")
    print(f"Per-task SR:")
    for task, s in sorted(stats["by_task"].items(), key=lambda x: -x[1]["sr"]):
        print(f"  {task}: {s['sr']:.0f}% ({s['success']}/{s['total']})")

    return demos_path


def _run_prompted_episode(task_gym_id, planner, headless, max_steps=20, seed=42):
    """Run one episode with LLM planner making all decisions."""
    import gymnasium as gym

    env = gym.make(task_gym_id, headless=headless)
    obs, info = env.reset(seed=seed)

    task_desc = obs.get("goal", "Complete the task")
    transitions = []
    action_history = []
    success = False

    for step in range(max_steps):
        # Extract elements from AXTree
        bg_elements = _extract_bg_elements_for_demo(obs)
        dom_texts = [el["text"] for el in bg_elements]
        dom_text_str = "\n".join(dom_texts[:20])

        # Ask planner for action
        plan = planner.plan(
            task_desc=task_desc,
            dom_text=dom_text_str,
            completed_waypoints=[],
            action_history=action_history[-3:],
        )

        # Convert planner output to action
        action_type, element_idx, bg_action = _planner_to_action(
            plan, bg_elements, task_desc
        )

        # Store transition
        transitions.append({
            "dom_texts": dom_texts[:32],
            "subgoal_text": plan.next_subgoal,
            "action_type": action_type,
            "element_idx": element_idx,
        })

        action_history.append(bg_action[:60])

        # Execute action
        try:
            next_obs, reward, terminated, truncated, info = env.step(bg_action)
        except Exception as e:
            break

        done = terminated or truncated
        bg_reward = info.get("rewards", {}).get("reward", 0)
        if terminated:
            raw_reward = obs.get("last_action_error", "")
            if bg_reward > 0 or (terminated and not truncated):
                success = True

        obs = next_obs

        # Check success from BrowserGym
        if info.get("task_done", False):
            success = info.get("task_reward", 0) > 0
            break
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
            props[p.get("name", "")] = p.get("value", {}).get("value", "")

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
        text = " ".join(text_parts)

        elements.append({
            "bid": bid, "role": role, "name": name, "text": text,
            "clickable": clickable, "editable": "editable" in props,
        })
        if len(elements) >= max_elements:
            break

    return elements or [{"bid": "0", "role": "generic", "name": "", "text": "[empty]",
                         "clickable": False, "editable": False}]


def _planner_to_action(plan, elements, task_desc):
    """Convert planner output to (action_type, element_idx, bg_action_string)."""
    import re

    skill = plan.skill
    subgoal = plan.next_subgoal.lower()
    fill_text = plan.skill_params.get("fill_text", "")

    # Determine action type
    if skill in ("fill_form", "search") or "type" in subgoal or "fill" in subgoal or "enter" in subgoal:
        action_type = 1  # TYPE
    elif skill == "scroll":
        action_type = 2  # SCROLL
    else:
        action_type = 0  # CLICK

    # Find best element
    element_idx = 0
    best_score = -1

    for i, el in enumerate(elements):
        score = 0
        role = el.get("role", "")
        name = el.get("name", "").lower()

        # Match by subgoal keywords
        for word in subgoal.split():
            if len(word) > 2 and word in name:
                score += 3

        # Prefer interactive elements
        if role in ("button", "link", "textbox", "combobox", "checkbox", "tab"):
            score += 1

        # For typing, prefer editable
        if action_type == 1 and el.get("editable"):
            score += 5

        # For clicking, prefer buttons/links
        if action_type == 0 and role in ("button", "link"):
            score += 2

        if score > best_score:
            best_score = score
            element_idx = i

    el = elements[element_idx]
    bid = el["bid"]

    if action_type == 1:
        # Extract fill text
        if not fill_text:
            matches = re.findall(r"['\"]([^'\"]+)['\"]", task_desc)
            fill_text = matches[0] if matches else "test"
        return action_type, element_idx, f'fill("{bid}", "{fill_text}")'
    elif action_type == 2:
        return action_type, element_idx, "scroll(0, 300)"
    else:
        return action_type, element_idx, f'click("{bid}")'


def sft_executor(args):
    """Phase 2: SFT the executor on collected demonstrations."""
    from webagent_rl_plus.executor.policy import ExecutorPolicy

    demos_path = args.demos_path or "outputs/demos.json"
    print(f"=== SFT TRAINING: loading demos from {demos_path} ===")

    with open(demos_path) as f:
        data = json.load(f)

    demos = data["demos"]
    print(f"Loaded {len(demos)} successful episodes")

    # Flatten transitions
    all_transitions = []
    for demo in demos:
        for t in demo["transitions"]:
            all_transitions.append(t)

    print(f"Total transitions: {len(all_transitions)}")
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

    optimizer = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.sft_lr,
    )

    # Training loop
    n_epochs = args.epochs
    batch_size = 32

    for epoch in range(n_epochs):
        random.shuffle(all_transitions)
        total_loss = 0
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

                batch_loss = batch_loss + type_loss + elem_loss

            batch_loss = batch_loss / max(len(batch), 1)
            optimizer.zero_grad()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            total_loss += batch_loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        print(f"  Epoch {epoch+1}/{n_epochs}: loss={avg_loss:.4f} ({n_batches} batches)")

    # Save checkpoint
    ckpt_path = args.ckpt_path or "outputs/sft_executor.pt"
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    torch.save(policy.state_dict(), ckpt_path)
    print(f"\n=== SFT DONE. Checkpoint saved to: {ckpt_path} ===")
    print(f"Use with PPO: add 'sft_checkpoint={ckpt_path}' to config")


def main():
    parser = argparse.ArgumentParser(description="Collect demos and SFT executor")
    parser.add_argument("--phase", choices=["collect", "sft", "both"], default="both")
    parser.add_argument("--n_episodes", type=int, default=50, help="Episodes per task for collection")
    parser.add_argument("--max_steps", type=int, default=20, help="Max steps per episode")
    parser.add_argument("--model_name", default="/models/Qwen3-8B", help="LLM model path")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--demos_path", default="outputs/demos.json")
    parser.add_argument("--ckpt_path", default="outputs/sft_executor.pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--sft_lr", type=float, default=5e-5)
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
