"""train_miniwob.py v21 — Critical bug fixes + unified training loop.

v21 changes (from v20):
  1. CRITICAL FIX: GAE now respects episode boundaries (was computing across episodes)
  2. CRITICAL FIX: Config aligned with ТЗ (lr=5e-6, gamma=0.95, etc.)
  3. UNIFIED PPO step: main loss + BC replay + SIL in ONE backward pass (was 3 separate)
  4. UPDATED TASK CATEGORIES: based on SFT v5 + merged demos (11 EASY, 8 MEDIUM, 5 HARD)
  5. SOFT PHASE TRANSITIONS: 30% old-phase tasks mixed in for 20 iters after transition
  6. DEBERTA EVAL-MODE LOCK: backbone stays in eval() during PPO train() (fixes dropout mismatch)
  7. PER-EPISODE GAE: transitions stored with episode_id for correct advantage computation
  8. BETTER LOGGING: per-task SR tracking, phase progress, value head diagnostics
  9. PROPER LOSS SCALING: PPO/BC/SIL losses averaged separately then combined (no gradient dilution)
"""

from __future__ import annotations

import csv
import os
import random
import re
import sys
import threading
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import gymnasium as gym
import browsergym.miniwob

import hydra
from omegaconf import DictConfig, OmegaConf

from webagent_rl_plus.executor.policy import ExecutorPolicy
from webagent_rl_plus.planner.llm_planner import build_planner
from webagent_rl_plus.reward.reward_fusion import RewardFusion
from webagent_rl_plus.curriculum.task_sampler import TaskSampler, TaskSpec, EpisodeStats
from webagent_rl_plus.utils.seed import set_global_seed
from webagent_rl_plus.executor.popart import PopArt
from webagent_rl_plus.utils.logging import get_logger

logger = get_logger(__name__)

_planner_lock = threading.Lock()


# ═══════════════════════════════════════════════════════════════════════════════
# TASK CATEGORIES v21: based on SFT v5 success rates
# ═══════════════════════════════════════════════════════════════════════════════

# Phase 1: EASY — SFT SR >70% (11 tasks, was 8)
EASY_TASKS = [
    "click-button",           # 96%
    "click-dialog",           # 98%
    "focus-text",             # 100%
    "enter-text",             # 100%
    "login-user",             # 100%
    "click-option",           # 100%
    "click-checkboxes",       # 94%   ← was MEDIUM
    "click-dialog-2",         # 94%   ← was MEDIUM
    "click-collapsible",      # 99%   ← was MEDIUM
    "click-button-sequence",  # 89%
    "enter-text-dynamic",     # 99%   ← was HARD
]
# Phase 2: MEDIUM — SFT SR 15-70% (8 tasks, was 10)
MEDIUM_TASKS = [
    "use-spinner",            # 42%
    "click-tab",              # 36%
    "click-color",            # 31%
    "focus-text-2",           # 28%
    "click-widget",           # 28%
    "navigate-tree",          # 26%
    "click-link",             # 24%
    "click-checkboxes-soft",  # 18%   ← was HARD
]
# Phase 3: HARD — have demos but low/zero SFT SR (5 tasks)
# v21.1: restored from EXCLUDED — demos_v5_merged.json has training data
HARD_TASKS = [
    "enter-date",             # 80 demos in merged
    "enter-time",             # 80 demos in merged
    "click-tab-2",            # 7 demos in merged
    "buy-ticket",             # 4 demos in merged
    "social-media",           # 3 demos in merged
]
# EXCLUDED — truly 0 demos, not trainable (4 tasks)
EXCLUDED_TASKS = [
    "email-inbox",            # 0 demos
    "search-engine",          # 0 demos
    "book-flight",            # 0 demos
    "choose-date",            # 0 demos
]
ALL_TASKS = EASY_TASKS + MEDIUM_TASKS + HARD_TASKS + EXCLUDED_TASKS


# ═══════════════════════════════════════════════════════════════════════════════
# REPLAY BUFFERS
# ═══════════════════════════════════════════════════════════════════════════════

class PhaseReplayBuffer:
    """Stores successful EPISODES per-phase for anti-forgetting replay.
    
    v21: stores entire episodes (not loose transitions) to preserve
    episode structure for correct GAE computation.
    """
    def __init__(self, max_episodes_per_phase: int = 200):
        self._buffers: dict[int, list[list[dict]]] = {}  # phase → [episode1, episode2, ...]
        self._max = max_episodes_per_phase

    def add_episode(self, phase: int, transitions: list[dict]):
        if phase not in self._buffers:
            self._buffers[phase] = []
        self._buffers[phase].append(transitions)
        if len(self._buffers[phase]) > self._max:
            self._buffers[phase] = self._buffers[phase][-self._max:]

    def sample_transitions(self, current_phase: int, n: int) -> list[dict]:
        """Sample n transitions from complete episodes of previous phases."""
        pool = []
        for ph, episodes in self._buffers.items():
            if ph < current_phase:
                for ep in episodes:
                    pool.extend(ep)
        if not pool:
            return []
        return random.choices(pool, k=min(n, len(pool)))

    def total_transitions(self) -> int:
        return sum(len(t) for eps in self._buffers.values() for t in eps)

    def phase_info(self) -> dict:
        return {ph: (len(eps), sum(len(t) for t in eps))
                for ph, eps in self._buffers.items()}


class SILReplayBuffer:
    """Stores successful trajectories for Self-Imitation Learning."""
    def __init__(self, max_size: int = 2000):
        self.buffer: list[dict] = []
        self.max_size = max_size

    def add(self, transitions: list[dict]):
        self.buffer.extend(transitions)
        if len(self.buffer) > self.max_size:
            self.buffer = self.buffer[-self.max_size:]

    def sample(self, n: int) -> list[dict]:
        if not self.buffer:
            return []
        return random.choices(self.buffer, k=min(n, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)


# ═══════════════════════════════════════════════════════════════════════════════
# TASK POOL
# ═══════════════════════════════════════════════════════════════════════════════

def build_task_pool() -> list[TaskSpec]:
    pool = []
    for task_name in ALL_TASKS:
        gym_id = f"browsergym/miniwob.{task_name}"
        if gym_id in gym.envs.registry:
            pool.append(TaskSpec(
                task_id=task_name,
                description=f"Complete the MiniWob task: {task_name.replace('-', ' ')}",
                start_url=f"miniwob:{task_name}",
                metadata={"gym_id": gym_id},
            ))
    n_active = len(EASY_TASKS) + len(MEDIUM_TASKS) + len(HARD_TASKS)
    logger.info(f"Task pool: {len(pool)} total, {n_active} active "
                f"({len(EASY_TASKS)}E + {len(MEDIUM_TASKS)}M + {len(HARD_TASKS)}H), "
                f"{len(EXCLUDED_TASKS)} excluded")
    return pool


# ═══════════════════════════════════════════════════════════════════════════════
# AXTree element extraction
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_bg_elements(obs: dict, max_elements: int = 64) -> list[dict]:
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
        if props.get("checked") is True:
            text_parts.append("[checked]")
        text = " ".join(text_parts)

        elements.append({
            "bid": bid, "role": role, "name": name, "text": text,
            "clickable": clickable, "editable": "editable" in props,
            "focusable": is_focusable,
        })
        if len(elements) >= max_elements:
            break

    return elements or [{"bid": "0", "role": "generic", "name": "",
                         "text": "[empty]", "clickable": False,
                         "editable": False, "focusable": False}]


# ═══════════════════════════════════════════════════════════════════════════════
# Goal extraction + fill text
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_goal_fields(goal: str) -> dict:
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


def _extract_fill_text(task_desc, element_name="", planner_fill_text="", goal_fields=None):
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
        for key in sorted(goal_fields.keys()):
            if key.startswith("text_"):
                return goal_fields[key]
        if goal_fields:
            return list(goal_fields.values())[0]
    matches = re.findall(r"['\"]([^'\"]+)['\"]", task_desc)
    if matches:
        return matches[0]
    words = task_desc.strip().split()
    return words[-1] if words else "test"


# ═══════════════════════════════════════════════════════════════════════════════
# Action converter
# ═══════════════════════════════════════════════════════════════════════════════

def _policy_to_browsergym_action(act_out, elements, dom_texts, task_desc="",
                                  planner_fill_text="", goal_fields=None):
    ACTION_CLICK, ACTION_TYPE, ACTION_SCROLL, ACTION_SELECT = 0, 1, 2, 3
    action_type = act_out["action_type"]
    element_idx = min(act_out["element_idx"], len(elements) - 1)
    el = elements[element_idx]
    bid, role, name = el["bid"], el.get("role", ""), el.get("name", "")
    editable = el.get("editable", False)

    if action_type == ACTION_CLICK:
        return f'click("{bid}")'
    elif action_type == ACTION_TYPE:
        if role in ("textbox", "searchbox", "input", "combobox", "spinbutton") or editable:
            fill_text = _extract_fill_text(task_desc, name, planner_fill_text, goal_fields)
            return f'fill("{bid}", "{fill_text}")'
        return f'click("{bid}")'
    elif action_type == ACTION_SCROLL:
        return "scroll(0, 300)"
    elif action_type == ACTION_SELECT:
        if role in ("option", "menuitem", "tab", "radio", "checkbox"):
            return f'click("{bid}")'
        return 'press("Enter")'
    return "noop()"


# ═══════════════════════════════════════════════════════════════════════════════
# Waypoint detection (dense reward signal)
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_waypoints(bg_action, action_history, prev_elements, curr_elements, achieved):
    new_wp = []
    if bg_action.startswith('fill(') and "text_entered" not in achieved:
        if not any('fill(' in a for a in action_history[:-1]):
            new_wp.append("text_entered")
    prev_bids = {el["bid"] for el in prev_elements}
    curr_bids = {el["bid"] for el in curr_elements}
    if len(curr_bids - prev_bids) > 2 and "page_changed" not in achieved:
        new_wp.append("page_changed")
    n_fills = sum(1 for a in action_history if 'fill(' in a)
    if n_fills >= 2 and "form_partial" not in achieved:
        new_wp.append("form_partial")
    return new_wp


# ═══════════════════════════════════════════════════════════════════════════════
# Episode runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_episode(task_name, policy, planner, reward_fusion_cfg, env_cfg,
                llm_cfg, device, seed, episode_id=0, use_rf=True) -> dict:
    """Run one episode. Returns transitions tagged with episode_id for GAE."""
    max_steps = env_cfg.get("max_steps_per_episode", 20)
    dom_k = env_cfg.get("dom_candidates_k", 64)
    planner_freq = llm_cfg.get("planner_call_freq", 10)
    waypoint_bonus = reward_fusion_cfg.get("waypoint_bonus", 0.05)  # v21: read from reward cfg

    gym_id = f"browsergym/miniwob.{task_name}"
    timeout_ms = env_cfg.get("step_timeout_s", 5) * 1000

    env = gym.make(gym_id, headless=env_cfg.get("headless", True), timeout=timeout_ms)
    rf = RewardFusion(reward_fusion_cfg, disabled=not use_rf)
    rf.reset()

    obs, info = env.reset(seed=seed)
    hidden = policy.init_hidden(device)
    current_subgoal = "Complete the task"
    planner_fill_text = ""
    action_history = []
    transitions = []
    total_reward = 0.0
    values = []
    success = False
    task_desc = obs.get("goal", "Complete the MiniWob task")
    goal_fields = _extract_goal_fields(task_desc)
    achieved_waypoints = set()
    prev_elements = []

    for step in range(max_steps):
        bg_elements = _extract_bg_elements(obs, max_elements=dom_k)
        dom_texts = [el["text"] for el in bg_elements] or ["[empty page]"]
        dom_text_str = "\n".join(dom_texts[:32])

        if step % planner_freq == 0:
            with _planner_lock:
                plan = planner.plan(
                    task_desc=task_desc,
                    dom_text=dom_text_str,
                    completed_waypoints=list(achieved_waypoints),
                    action_history=action_history[-5:],
                )
            current_subgoal = plan.next_subgoal
            planner_fill_text = plan.skill_params.get("fill_text", "")

        policy.eval()
        with torch.no_grad():
            act_out = policy.act(dom_texts, current_subgoal, hidden)

        hidden = act_out["new_hidden"]
        values.append(act_out["value"].item())

        bg_action = _policy_to_browsergym_action(
            act_out, bg_elements, dom_texts, task_desc,
            planner_fill_text, goal_fields
        )

        try:
            next_obs, bg_reward, terminated, truncated, step_info = env.step(bg_action)
        except Exception as e:
            logger.debug(f"Step error: {e}")
            break

        task_info = step_info.get("task_info", {})
        done = terminated or truncated or bool(task_info.get("DONE_GLOBAL", False))
        success = bool(task_info.get("DONE_GLOBAL", False) and
                       task_info.get("REWARD_GLOBAL", 0) > 0)

        action_history.append(bg_action[:60])

        # Binary reward + waypoint bonuses
        if done and success:
            step_reward = 1.0
        elif done and not success:
            step_reward = -0.1
        else:
            step_reward = -0.01

        next_elements = _extract_bg_elements(next_obs, max_elements=dom_k) if not done else bg_elements
        auto_wp = _detect_waypoints(bg_action, action_history, prev_elements, next_elements, achieved_waypoints)
        achieved_waypoints.update(auto_wp)

        if auto_wp and not done:
            step_reward += len(auto_wp) * waypoint_bonus

        total_reward += step_reward
        transitions.append({
            "dom_texts": dom_texts[:32],
            "subgoal_text": current_subgoal,
            "action_type": act_out["action_type"],
            "element_idx": act_out["element_idx"],
            "log_prob": act_out["log_prob"].item(),
            "value": act_out["value"].item(),
            "reward": step_reward,
            "done": done,
            "hidden": hidden.detach().cpu(),
            "episode_id": episode_id,  # v21: tag for GAE boundary detection
            "task_id": task_name,
        })

        prev_elements = bg_elements
        obs = next_obs
        if done:
            break

    env.close()
    return {
        "transitions": transitions,
        "total_reward": total_reward,
        "success": success,
        "n_steps": len(transitions),
        "value_variance": float(np.var(values)) if values else 0.0,
        "task_id": task_name,
        "action_history": action_history,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Episode collection (sequential — Playwright greenlet constraint)
# ═══════════════════════════════════════════════════════════════════════════════

def collect_episodes(
    tasks: list[TaskSpec],
    policy,
    planner,
    cfg: dict,
    device,
    base_seed: int,
    episode_id_start: int = 0,
) -> list[dict]:
    """Collect episodes sequentially (Playwright incompatible with threading)."""
    use_rf = cfg.get("use_reward_fusion", True)
    env_cfg = cfg["env"]
    rf_cfg = cfg["reward"]
    llm_cfg = cfg.get("llm", {})

    results = []
    for i, task in enumerate(tasks):
        try:
            result = run_episode(
                task.task_id, policy, planner, rf_cfg, env_cfg, llm_cfg,
                device, base_seed + i, episode_id=episode_id_start + i,
                use_rf=use_rf,
            )
            results.append(result)
        except Exception as e:
            logger.warning(f"Episode failed [{task.task_id}]: {e}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# PER-EPISODE GAE (v21 critical fix)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_gae_per_episode(transitions: list[dict], gamma: float, lam: float) -> tuple[list[float], list[float]]:
    """Compute GAE respecting episode boundaries.
    
    v21 CRITICAL FIX: v20 computed GAE over a flat buffer, mixing transitions
    from different episodes. This caused incorrect advantage estimates when
    a terminal state from episode A was followed by the first state of episode B.
    
    Now we split by episode_id and compute GAE independently per episode.
    """
    # Group transitions by episode
    episodes = defaultdict(list)
    episode_order = []  # track original order
    for i, t in enumerate(transitions):
        ep_id = t.get("episode_id", 0)
        episodes[ep_id].append((i, t))
        if ep_id not in episode_order:
            episode_order.append(ep_id)

    returns = [0.0] * len(transitions)
    advantages = [0.0] * len(transitions)

    for ep_id in episode_order:
        ep_transitions = episodes[ep_id]
        ep_len = len(ep_transitions)
        if ep_len == 0:
            continue

        # Compute GAE for this episode
        gae = 0.0
        for t_local in reversed(range(ep_len)):
            orig_idx, trans = ep_transitions[t_local]
            value = trans["value"]
            reward = trans["reward"]
            done = trans["done"]

            if t_local + 1 < ep_len:
                next_value = ep_transitions[t_local + 1][1]["value"]
            else:
                next_value = 0.0  # terminal

            # If done, next_value should be 0 (no future reward)
            mask = 1.0 - float(done)
            delta = reward + gamma * next_value * mask - value
            gae = delta + gamma * lam * mask * gae

            advantages[orig_idx] = gae
            returns[orig_idx] = gae + value

    return returns, advantages


# ═══════════════════════════════════════════════════════════════════════════════
# UNIFIED PPO UPDATE (v21)
# ═══════════════════════════════════════════════════════════════════════════════

def ppo_update(policy, optimizer, transitions, cfg, device,
               entropy_coeff=None, popart=None, sil_buffer=None,
               sft_ref_policy=None, phase_replay=None, current_phase=1) -> dict:
    """Unified PPO update with integrated replay and SIL.
    
    v21 changes:
    - GAE computed per-episode (critical bug fix)
    - BC replay and SIL losses integrated into main PPO backward pass
    - Single optimizer.step() per mini-batch (was 3 separate steps)
    """
    ppo_cfg = cfg["ppo"]
    n_action_types = cfg["executor"].get("n_action_types", 4)
    ent_coeff = entropy_coeff if entropy_coeff is not None else ppo_cfg["entropy_coeff"]
    kl_coeff = ppo_cfg.get("kl_penalty_coeff",
                           cfg.get("llm", {}).get("kl_penalty_coeff", 0.15))
    bc_weight = ppo_cfg.get("bc_replay_weight", 0.3)
    sil_weight = ppo_cfg.get("sil_weight", 0.1)

    # ── v21: Per-episode GAE (CRITICAL FIX) ────────────────────────────────
    gamma = ppo_cfg["gamma"]
    lam = ppo_cfg["gae_lambda"]
    returns, advantages = compute_gae_per_episode(transitions, gamma, lam)

    # PopArt normalization of returns
    if popart is not None:
        task_returns = defaultdict(list)
        for i, t in enumerate(transitions):
            tid = t.get("task_id", "unknown")
            task_returns[tid].append((i, returns[i]))

        normalized_returns = list(returns)
        for tid, idx_ret_pairs in task_returns.items():
            for idx, ret in idx_ret_pairs:
                normalized_returns[idx] = popart.normalize(
                    torch.tensor(ret, dtype=torch.float32), tid
                ).item()
        for tid, idx_ret_pairs in task_returns.items():
            raw = np.array([r for _, r in idx_ret_pairs])
            popart.update_stats(tid, raw)
        ret_t = torch.tensor(normalized_returns, dtype=torch.float32, device=device)
    else:
        ret_t = torch.tensor(returns, dtype=torch.float32, device=device)

    adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)
    if adv_t.numel() > 1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    old_lp = torch.tensor([t["log_prob"] for t in transitions],
                          dtype=torch.float32, device=device)
    act_types = torch.tensor([t["action_type"] for t in transitions],
                             dtype=torch.long, device=device).clamp(0, n_action_types - 1)
    elem_idxs = torch.tensor([t["element_idx"] for t in transitions],
                             dtype=torch.long, device=device)

    # ── Prepare replay samples ──────────────────────────────────────────────
    replay_transitions = []
    if phase_replay is not None and current_phase > 1:
        n_replay = max(1, len(transitions) // 5)
        replay_transitions = phase_replay.sample_transitions(current_phase, n_replay)

    sil_samples = []
    if sil_buffer is not None and len(sil_buffer) > 0:
        sil_samples = sil_buffer.sample(min(ppo_cfg["mini_batch_size"] * 2, len(sil_buffer)))

    # ── PPO training loop ───────────────────────────────────────────────────
    total_pl, total_vl, total_ent, total_kl = 0.0, 0.0, 0.0, 0.0
    n_updates = 0
    mb = ppo_cfg["mini_batch_size"]

    policy.train()
    # v21 FIX: Keep frozen DeBERTa in eval mode to prevent dropout mismatch.
    # policy.train() recursively sets ALL submodules to train mode including
    # frozen backbone → dropout enabled during PPO but disabled during collection
    # → log_prob mismatch → noisy PPO ratios → training instability.
    if hasattr(policy.dom_encoder, '_backbone'):
        policy.dom_encoder._backbone.eval()

    for epoch in range(ppo_cfg["ppo_epochs"]):
        idx = torch.randperm(len(transitions))
        for start in range(0, len(transitions), mb):
            batch = idx[start:start + mb]
            if len(batch) < 2:
                continue

            ppo_losses = []

            # ── Main PPO losses ─────────────────────────────────────────────
            for i in batch:
                i = i.item()
                t = transitions[i]
                n_elems = len(t["dom_texts"])
                safe_elem = elem_idxs[i].clamp(0, max(0, n_elems - 1))

                stored_hidden = t.get("hidden")
                if stored_hidden is not None:
                    stored_hidden = stored_hidden.to(device)

                ev = policy.evaluate_actions(
                    t["dom_texts"], t["subgoal_text"],
                    act_types[i], safe_elem, hidden=stored_hidden,
                )
                ratio = torch.exp(ev["log_prob"] - old_lp[i])
                a = adv_t[i]
                pl = -torch.min(
                    ratio * a,
                    torch.clamp(ratio, 1 - ppo_cfg["clip_epsilon"],
                                1 + ppo_cfg["clip_epsilon"]) * a
                )
                vl = nn.functional.mse_loss(ev["value"], ret_t[i]) * ppo_cfg["value_loss_coeff"]
                ent = -ev["entropy"] * ent_coeff

                # KL penalty vs SFT reference
                kl_loss = torch.tensor(0.0, device=device)
                if sft_ref_policy is not None:
                    with torch.no_grad():
                        ref_ev = sft_ref_policy.evaluate_actions(
                            t["dom_texts"], t["subgoal_text"],
                            act_types[i], safe_elem, hidden=stored_hidden,
                        )
                    kl_loss = (ref_ev["log_prob"] - ev["log_prob"]).pow(2) * kl_coeff

                ppo_losses.append(pl + vl + ent + kl_loss)
                total_pl += pl.item()
                total_vl += vl.item()
                total_ent += ev["entropy"].item()
                total_kl += kl_loss.item()
                n_updates += 1

            # v21 FIX #3: Compute separate means per loss type, then sum.
            # Previously all losses were in one list → mean() diluted PPO
            # gradient by up to 3x when BC+SIL were active.
            if not ppo_losses:
                continue
            combined_loss = torch.stack(ppo_losses).mean()

            # ── BC replay losses (separate mean, weighted) ──────────────────
            if replay_transitions:
                bc_losses = []
                n_bc = min(len(batch), len(replay_transitions))
                bc_sample = random.sample(replay_transitions, n_bc)
                for t in bc_sample:
                    dom_texts = t["dom_texts"][:32]
                    if not dom_texts:
                        continue
                    at = torch.tensor(t["action_type"], dtype=torch.long,
                                      device=device).clamp(0, n_action_types - 1)
                    ei = torch.tensor(t["element_idx"], dtype=torch.long,
                                      device=device).clamp(0, max(0, len(dom_texts) - 1))
                    ev = policy.evaluate_actions(dom_texts, t["subgoal_text"], at, ei)
                    bc_losses.append(-ev["log_prob"])
                if bc_losses:
                    combined_loss = combined_loss + torch.stack(bc_losses).mean() * bc_weight

            # ── SIL losses (separate mean, weighted) ────────────────────────
            if sil_samples:
                sil_losses = []
                n_sil = min(len(batch), len(sil_samples))
                sil_batch = random.sample(sil_samples, n_sil)
                for t in sil_batch:
                    dom_texts = t["dom_texts"][:32]
                    if not dom_texts:
                        continue
                    ret = t.get("return", t["reward"])
                    if ret <= 0:
                        continue
                    at = torch.tensor(t["action_type"], dtype=torch.long,
                                      device=device).clamp(0, n_action_types - 1)
                    ei = torch.tensor(t["element_idx"], dtype=torch.long,
                                      device=device).clamp(0, max(0, len(dom_texts) - 1))
                    ev = policy.evaluate_actions(dom_texts, t["subgoal_text"], at, ei)
                    sil_losses.append(-ev["log_prob"] * min(ret, 1.0))
                if sil_losses:
                    combined_loss = combined_loss + torch.stack(sil_losses).mean() * sil_weight

            # ── Single backward with correctly-scaled loss ──────────────────
            optimizer.zero_grad()
            combined_loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg["max_grad_norm"])
            optimizer.step()

    n = max(1, n_updates)
    return {
        "policy_loss": total_pl / n,
        "value_loss": total_vl / n,
        "entropy": total_ent / n,
        "kl": total_kl / n,
        "n_ppo_updates": n_updates,
        "n_replay": len(replay_transitions),
        "n_sil": len(sil_samples),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PER-TASK SUCCESS TRACKER (v21)
# ═══════════════════════════════════════════════════════════════════════════════

class TaskSuccessTracker:
    """Tracks per-task rolling success rate for logging and diagnostics."""
    def __init__(self, window: int = 50):
        self._window = window
        self._history: dict[str, list[bool]] = defaultdict(list)

    def update(self, task_id: str, success: bool):
        self._history[task_id].append(success)
        if len(self._history[task_id]) > self._window:
            self._history[task_id] = self._history[task_id][-self._window:]

    def get_sr(self, task_id: str) -> float:
        h = self._history.get(task_id, [])
        return sum(h) / max(len(h), 1)

    def get_all_sr(self) -> dict[str, tuple[float, int]]:
        """Returns {task_id: (success_rate, n_episodes)}."""
        return {tid: (sum(h) / max(len(h), 1), len(h))
                for tid, h in self._history.items()}

    def overall_sr(self) -> float:
        all_results = [s for h in self._history.values() for s in h[-self._window:]]
        return sum(all_results) / max(len(all_results), 1)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

@hydra.main(config_path="config", config_name="default", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logger.info("=" * 60)
    logger.info("WebAgent-RL+ v21 | Fixed GAE + Unified Replay + Updated Tasks")
    logger.info("=" * 60)

    set_global_seed(cfg.seed)
    config = OmegaConf.to_container(cfg, resolve=True)

    run_name = config.get("run_name", None)
    if run_name is None:
        parts = []
        if not config.get("use_curriculum", True): parts.append("no_curr")
        if not config.get("use_reward_fusion", True): parts.append("no_rf")
        if not config.get("use_hierarchy", True): parts.append("no_hier")
        if not parts: parts = ["full"]
        run_name = "_".join(parts) + f"_s{cfg.seed}"

    logger.info(f"Run name: {run_name} | seed={cfg.seed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_mode = config["executor"].get("encoder_mode", "simple")
    logger.info(f"Device: {device} | Encoder: {encoder_mode}")

    # ── Policy ────────────────────────────────────────────────────────────────
    policy = ExecutorPolicy(
        hidden_dim=config["executor"].get("hidden_dim", 256),
        n_action_types=config["executor"].get("n_action_types", 4),
        encoder_mode=encoder_mode,
    ).to(device)

    planner = build_planner(config.get("llm", {}), use_llm=bool(cfg.use_llm))

    # ── Load SFT checkpoint ───────────────────────────────────────────────────
    sft_ckpt = config.get("sft_checkpoint", None)
    sft_ref_policy = None
    if sft_ckpt and os.path.exists(sft_ckpt):
        logger.info(f"Loading SFT: {sft_ckpt}")
        state = torch.load(sft_ckpt, map_location=device)
        # v21: handle both raw state_dict and wrapped {"policy_state_dict": ...} formats
        if isinstance(state, dict) and "policy_state_dict" in state:
            state = state["policy_state_dict"]
        policy.load_state_dict(state, strict=False)

        sft_ref_policy = ExecutorPolicy(
            hidden_dim=config["executor"].get("hidden_dim", 256),
            n_action_types=config["executor"].get("n_action_types", 4),
            encoder_mode=encoder_mode,
        ).to(device)
        sft_ref_policy.load_state_dict(state, strict=False)
        sft_ref_policy.eval()
        for p in sft_ref_policy.parameters():
            p.requires_grad = False
        if encoder_mode == "deberta" and hasattr(policy.dom_encoder, '_backbone'):
            sft_ref_policy.dom_encoder._backbone = policy.dom_encoder._backbone
            sft_ref_policy.dom_encoder._tokenizer = policy.dom_encoder._tokenizer
        logger.info("SFT loaded + KL ref policy (shared DeBERTa)")

    # ── v21: Optimizer with separate value LR (from config, not hardcoded) ────
    actor_params, value_params = [], []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        (value_params if "value_net" in name else actor_params).append(param)

    actor_lr = config["ppo"]["learning_rate"]
    value_lr = config["ppo"].get("value_learning_rate", actor_lr)  # v21: separate config
    optimizer = optim.Adam([
        {"params": actor_params, "lr": actor_lr},
        {"params": value_params, "lr": value_lr},
    ])
    logger.info(f"Optimizer: actor_lr={actor_lr:.2e}, value_lr={value_lr:.2e}")

    # ── PopArt ────────────────────────────────────────────────────────────────
    popart_cfg = config.get("popart", {})
    popart = PopArt(
        n_tasks=popart_cfg.get("n_tasks", len(ALL_TASKS)),
        value_linear=policy.value_net[-1],
        beta=popart_cfg.get("beta", 5e-4),
    )

    # ── Task sampler ──────────────────────────────────────────────────────────
    task_pool = build_task_pool()
    task_sampler = TaskSampler(
        config=config["curriculum"], task_pool=task_pool,
        disable_curriculum=not config.get("use_curriculum", True),
    )

    # ── Training config ───────────────────────────────────────────────────────
    total_steps = config["ppo"]["total_env_steps"]
    rollout_size = config["ppo"]["rollout_size"]
    ckpt_freq = config["ppo"]["checkpoint_every_n_iters"]
    entropy_start = config["ppo"].get("entropy_coeff", 0.15)
    entropy_end = config["ppo"].get("entropy_coeff_end", 0.03)

    logger.info(f"Entropy: {entropy_start} -> {entropy_end}")
    logger.info(f"KL coeff: {config.get('llm', {}).get('kl_penalty_coeff', 0.15)}")
    logger.info(f"PPO: lr={actor_lr}, clip={config['ppo']['clip_epsilon']}, "
                f"gamma={config['ppo']['gamma']}, epochs={config['ppo']['ppo_epochs']}, "
                f"rollout={rollout_size}, mb={config['ppo']['mini_batch_size']}")

    ckpt_dir = os.path.join(config["ppo"].get("checkpoint_dir", "checkpoints"), run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # ── CSV logging ───────────────────────────────────────────────────────────
    metrics_path = os.path.join("outputs", f"{run_name}.csv")
    mf = open(metrics_path, "w", newline="")
    mw = csv.writer(mf)
    mw.writerow(["iteration", "env_steps", "reward", "success_pct",
                 "policy_loss", "value_loss", "entropy", "kl",
                 "task", "phase", "replay_size", "overall_sr"])
    mf.flush()

    # ── Phase setup ───────────────────────────────────────────────────────────
    PHASE_TASKS = {
        1: set(EASY_TASKS),
        2: set(MEDIUM_TASKS),
        3: set(HARD_TASKS),
    }
    PHASE_REGRESSION = {
        1: set(),
        2: set(EASY_TASKS),
        3: set(EASY_TASKS) | set(MEDIUM_TASKS),
    }
    max_phase = max(ph for ph, tasks in PHASE_TASKS.items() if tasks)  # 3
    curriculum_phase = 1
    phase_sr_threshold = {1: 0.75, 2: 0.45, 3: 0.25}  # HARD threshold low — sparse reward
    phase_min_episodes = 100
    rolling_successes = []
    rolling_episode_count = 0
    REGRESSION_INTERVAL = 3

    # v21.1: Soft transitions + permanent old-phase mixing
    phase_transition_iter = 0
    SOFT_TRANSITION_ITERS = 50
    SOFT_TRANSITION_MIX = 0.4
    PERMANENT_EASY_MIX = 0.2                    # always mix previous phase tasks

    n_active = len(EASY_TASKS) + len(MEDIUM_TASKS) + len(HARD_TASKS)
    logger.info(f"v21 curriculum: {max_phase} phases ({len(EASY_TASKS)}E+{len(MEDIUM_TASKS)}M"
                f"+{len(HARD_TASKS)}H = {n_active} active tasks), "
                f"{len(EXCLUDED_TASKS)} excluded")

    # ── Buffers ───────────────────────────────────────────────────────────────
    phase_replay = PhaseReplayBuffer(max_episodes_per_phase=200)
    buffer = []
    sil_replay = SILReplayBuffer(max_size=2000)
    task_tracker = TaskSuccessTracker(window=50)
    env_steps = 0
    iteration = 0
    episode_id_counter = 0
    episode_rewards = []
    episode_successes = []
    all_task_stats = []

    best_sr = 0.0
    best_iter = 0

    logger.info(f"Training | steps={total_steps} | rollout={rollout_size}")

    while env_steps < total_steps:
        # ── Sample tasks for this iteration ───────────────────────────────────
        is_regression = (iteration > 0 and iteration % REGRESSION_INTERVAL == 0
                         and curriculum_phase > 1)

        if is_regression:
            reg_pool = [t for t in task_sampler._tasks.values()
                        if t.task_id in PHASE_REGRESSION[curriculum_phase]]
            tasks = [random.choice(reg_pool)] if reg_pool else task_sampler.sample(n=1)
        else:
            allowed = PHASE_TASKS.get(curriculum_phase, set())

            # v21.1: Decide whether this iteration samples from old phase
            sample_old = False
            if curriculum_phase > 1:
                # Soft transition period: higher mix rate
                if iteration - phase_transition_iter < SOFT_TRANSITION_ITERS:
                    sample_old = random.random() < SOFT_TRANSITION_MIX
                # After soft transition: permanent lower mix rate
                else:
                    sample_old = random.random() < PERMANENT_EASY_MIX

            if sample_old:
                old_tasks = PHASE_TASKS.get(curriculum_phase - 1, set())
                pool = [t for t in task_sampler._tasks.values()
                        if t.task_id in old_tasks]
            else:
                pool = [t for t in task_sampler._tasks.values()
                        if t.task_id in allowed]

            if pool:
                tasks = [random.choice(pool)]
            else:
                tasks = task_sampler.sample(n=1)

        # ── Collect episodes ──────────────────────────────────────────────────
        results = collect_episodes(
            tasks=tasks, policy=policy, planner=planner,
            cfg=config, device=device, base_seed=cfg.seed + env_steps,
            episode_id_start=episode_id_counter,
        )
        episode_id_counter += len(results)

        for result in results:
            task_id = result["task_id"]
            buffer.extend(result["transitions"])
            env_steps += result["n_steps"]
            episode_rewards.append(result["total_reward"])
            episode_successes.append(float(result["success"]))
            task_tracker.update(task_id, result["success"])

            # Store successful episodes in replay buffers
            if result["success"] and result["transitions"]:
                phase_replay.add_episode(curriculum_phase, result["transitions"])

                # SIL returns — use copies to avoid mutating shared dicts
                gamma_sil = config["ppo"]["gamma"]
                running_ret = 0.0
                sil_transitions = []
                for t_sil in reversed(result["transitions"]):
                    running_ret = t_sil["reward"] + gamma_sil * running_ret
                    t_copy = dict(t_sil)  # shallow copy
                    t_copy["return"] = running_ret
                    sil_transitions.insert(0, t_copy)
                sil_replay.add(sil_transitions)

            planner.add_exemplar(task_id, result.get("action_history", []), result["success"])
            all_task_stats.append(EpisodeStats(
                task_id=task_id, success=result["success"],
                n_steps=result["n_steps"], total_reward=result["total_reward"],
                value_variance=result["value_variance"],
            ))

            if not is_regression:
                rolling_successes.append(float(result["success"]))
                rolling_episode_count += 1
                if len(rolling_successes) > 60:
                    rolling_successes = rolling_successes[-60:]

        # ── Phase transition ──────────────────────────────────────────────────
        if (rolling_episode_count >= phase_min_episodes
                and curriculum_phase < max_phase
                and len(rolling_successes) >= 30):
            rolling_sr = sum(rolling_successes) / len(rolling_successes)
            threshold = phase_sr_threshold.get(curriculum_phase, 0.35)
            if rolling_sr >= threshold:
                old_phase = curriculum_phase
                curriculum_phase = min(curriculum_phase + 1, max_phase)
                rolling_successes = []
                rolling_episode_count = 0
                phase_transition_iter = iteration
                ph_tasks = PHASE_TASKS[curriculum_phase]
                logger.info(f"=== PHASE {old_phase} → {curriculum_phase} === "
                           f"(SR={rolling_sr*100:.0f}% >= {threshold*100}%) "
                           f"Tasks: {', '.join(sorted(ph_tasks))}")

        for stats in all_task_stats:
            task_sampler.update(stats)
        all_task_stats.clear()

        # ── PPO update ────────────────────────────────────────────────────────
        if len(buffer) >= rollout_size:
            progress = min(1.0, env_steps / total_steps)
            ent_c = entropy_start + (entropy_end - entropy_start) * progress

            ppo_batch = buffer[:rollout_size]
            metrics = ppo_update(
                policy, optimizer, ppo_batch, config, device,
                entropy_coeff=ent_c, popart=popart, sil_buffer=sil_replay,
                sft_ref_policy=sft_ref_policy,
                phase_replay=phase_replay, current_phase=curriculum_phase,
            )
            buffer = buffer[rollout_size:]
            iteration += 1

            # ── Logging ───────────────────────────────────────────────────────
            cur_r = [r["total_reward"] for r in results]
            avg_r = np.mean(cur_r) if cur_r else 0.0
            cur_s = [float(r["success"]) for r in results]
            avg_s = np.mean(cur_s) * 100 if cur_s else 0.0
            last_tasks = ",".join(r["task_id"] for r in results[-3:])
            overall_sr = task_tracker.overall_sr()

            # Track best
            if overall_sr > best_sr:
                best_sr = overall_sr
                best_iter = iteration

            logger.info(
                f"[Iter {iteration:4d}] steps={env_steps:6d} | "
                f"r={avg_r:+.3f} | sr={avg_s:.0f}% | overall={overall_sr*100:.1f}% | "
                f"pl={metrics['policy_loss']:.4f} | vl={metrics['value_loss']:.4f} | "
                f"ent={metrics['entropy']:.3f} | kl={metrics['kl']:.4f} | "
                f"ph={curriculum_phase} | tasks={last_tasks} | "
                f"best={best_sr*100:.1f}%@{best_iter}"
            )
            mw.writerow([
                iteration, env_steps, f"{avg_r:.4f}", f"{avg_s:.2f}",
                f"{metrics['policy_loss']:.4f}", f"{metrics['value_loss']:.4f}",
                f"{metrics['entropy']:.4f}", f"{metrics['kl']:.4f}",
                last_tasks, curriculum_phase,
                phase_replay.total_transitions(), f"{overall_sr:.4f}",
            ])
            mf.flush()

            # ── Per-task SR report every 25 iterations ────────────────────────
            if iteration % 25 == 0:
                all_sr = task_tracker.get_all_sr()
                logger.info(f"--- Per-task SR (iter {iteration}) ---")
                for tid, (sr, n) in sorted(all_sr.items(), key=lambda x: -x[1][0]):
                    if n > 0:
                        logger.info(f"  {tid:25s}: {sr*100:5.1f}% ({n} eps)")

            # ── Checkpointing ─────────────────────────────────────────────────
            if iteration % ckpt_freq == 0:
                ckpt_path = os.path.join(ckpt_dir, f"iter_{iteration:05d}.pt")
                latest_path = os.path.join(ckpt_dir, "latest.pt")
                save_data = {
                    "iteration": iteration, "env_steps": env_steps,
                    "run_name": run_name, "seed": cfg.seed,
                    "policy_state_dict": policy.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "curriculum_phase": curriculum_phase,
                    "best_sr": best_sr, "best_iter": best_iter,
                }
                torch.save(save_data, ckpt_path)
                torch.save(save_data, latest_path)
                logger.info(f"Checkpoint: {ckpt_path}")

            # v21: Save best model separately
            if overall_sr >= best_sr and iteration > 10:
                best_path = os.path.join(ckpt_dir, "best.pt")
                torch.save({
                    "iteration": iteration,
                    "policy_state_dict": policy.state_dict(),
                    "best_sr": best_sr,
                }, best_path)

    # ── Final ─────────────────────────────────────────────────────────────────
    final_path = os.path.join(ckpt_dir, f"policy_{run_name}_final.pt")
    torch.save({"policy_state_dict": policy.state_dict(),
                "run_name": run_name, "seed": cfg.seed,
                "best_sr": best_sr, "best_iter": best_iter}, final_path)
    mf.close()

    final_sr = np.mean(episode_successes[-50:]) * 100 if episode_successes else 0
    logger.info(f"Done. Final SR (last 50): {final_sr:.1f}% | Best: {best_sr*100:.1f}% @ iter {best_iter}")


if __name__ == "__main__":
    main()