"""train_miniwob.py v22p — v22 + parallel browser collection.

v22 = v13 approach (that gave 68.8%) + v21 critical bugfixes.
v22p = v22 + multiprocessing browser workers (parallel_collect.py).

When n_parallel_envs > 1, spawns N browser processes (CPU only).
Main process handles GPU inference (policy + planner).
Workers never load torch/models → no extra VRAM.
Fallback to sequential if parallel_collect.py not found."""

from __future__ import annotations

import csv
import os
import random
import re
import signal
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
from webagent_rl_plus.env.verifier import VerifyResult
from webagent_rl_plus.curriculum.task_sampler import TaskSampler, TaskSpec, EpisodeStats
from webagent_rl_plus.utils.seed import set_global_seed
from webagent_rl_plus.executor.popart import PopArt
from webagent_rl_plus.utils.logging import get_logger

logger = get_logger(__name__)

_planner_lock = threading.Lock()


# ═══════════════════════════════════════════════════════════════════════════════
# TASK CATEGORIES (based on SFT v5 + merged demos)
# ═══════════════════════════════════════════════════════════════════════════════

EASY_TASKS = [
    "click-button", "click-dialog", "focus-text", "enter-text",
    "login-user", "click-option", "click-checkboxes", "click-dialog-2",
    "click-collapsible", "click-button-sequence", "enter-text-dynamic",
]
MEDIUM_TASKS = [
    "use-spinner", "click-tab", "click-color", "focus-text-2",
    "click-widget", "navigate-tree", "click-link", "click-checkboxes-soft",
]
HARD_TASKS = [
    "enter-date", "enter-time", "click-tab-2", "buy-ticket", "social-media",
]
EXCLUDED_TASKS = [
    "email-inbox", "search-engine", "book-flight", "choose-date",
]
ALL_TASKS = EASY_TASKS + MEDIUM_TASKS + HARD_TASKS + EXCLUDED_TASKS


# ═══════════════════════════════════════════════════════════════════════════════
# SIL REPLAY BUFFER (v13 style)
# ═══════════════════════════════════════════════════════════════════════════════

class SILReplayBuffer:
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
    logger.info(f"Task pool: {len(pool)} registered, {n_active} active, {len(EXCLUDED_TASKS)} excluded")
    return pool


# ═══════════════════════════════════════════════════════════════════════════════
# DOM EXTRACTION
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
        if props.get("editable"):
            text_parts.append("[editable]")
        if props.get("checked") is True:
            text_parts.append("[checked]")
        elements.append({
            "bid": bid, "role": role, "name": name, "text": " ".join(text_parts),
            "clickable": clickable, "editable": "editable" in props, "focusable": is_focusable,
        })
        if len(elements) >= max_elements:
            break
    return elements or [{"bid": "0", "role": "generic", "name": "",
                         "text": "[empty]", "clickable": False,
                         "editable": False, "focusable": False}]


# ═══════════════════════════════════════════════════════════════════════════════
# GOAL + FILL TEXT (v13 logic — includes date/time handling)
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


def _extract_fill_text(task_desc, element_name="", planner_fill_text="", goal_fields=None,
                       elements=None, element_idx=None):
    el_lower = element_name.lower()

    # ── Priority 1: field-specific matches from goal_fields ──────────────
    if goal_fields:
        if "password" in el_lower or "pass" in el_lower:
            for key in ("password", "pass"):
                if key in goal_fields:
                    return goal_fields[key]
        if any(k in el_lower for k in ("user", "login", "email")):
            for key in ("username", "user", "login", "email"):
                if key in goal_fields:
                    return goal_fields[key]
        # Exact key match in element name (skip if name is empty!)
        if el_lower.strip():
            for key, val in goal_fields.items():
                if key in el_lower or el_lower in key:
                    return val
        if "date" in el_lower:
            for key, val in goal_fields.items():
                if "date" in key:
                    return val
        if "time" in el_lower:
            for key, val in goal_fields.items():
                if "time" in key:
                    return val

    # ── Priority 1b: POSITIONAL matching for empty-name textboxes ────────
    # login-user has textboxes with empty names; use position to distinguish
    if goal_fields and elements is not None and element_idx is not None and not el_lower.strip():
        TEXTBOX_ROLES = {"textbox", "searchbox", "input", "combobox"}
        textbox_bids = []
        for e in elements:
            r = e.get("role", "")
            if r in TEXTBOX_ROLES or e.get("editable", False):
                textbox_bids.append(e["bid"])
        current_bid = elements[min(element_idx, len(elements)-1)]["bid"]
        if current_bid in textbox_bids:
            pos = textbox_bids.index(current_bid)
            ordered_keys = []
            for k in ("username", "user", "login", "email"):
                if k in goal_fields:
                    ordered_keys.append(k)
                    break
            for k in ("password", "pass"):
                if k in goal_fields:
                    ordered_keys.append(k)
                    break
            for k in goal_fields:
                if k not in ordered_keys:
                    ordered_keys.append(k)
            if pos < len(ordered_keys):
                return goal_fields[ordered_keys[pos]]

    # ── Priority 2: planner fill_text (for generic/unnamed fields) ───────
    if planner_fill_text and planner_fill_text not in ("", "test", "null", "None"):
        return planner_fill_text

    # ── Priority 3: remaining goal_fields (positional fallback) ──────────
    if goal_fields:
        for key in sorted(goal_fields.keys()):
            if key.startswith("text_"):
                return goal_fields[key]
        if goal_fields:
            return list(goal_fields.values())[0]

    # ── Priority 4: regex extraction from task description ───────────────
    task_lower = task_desc.lower()
    if "password" in el_lower:
        m = re.search(r"password\s*[:\s]*['\"]([^'\"]+)['\"]", task_lower)
        if m:
            return m.group(1)
    if any(k in el_lower for k in ("user", "login", "email")):
        m = re.search(r"(?:username|user|login|email)\s*[:\s]*['\"]([^'\"]+)['\"]", task_lower)
        if m:
            return m.group(1)
    if "date" in el_lower or "date" in task_lower:
        m = re.search(r'(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})', task_desc)
        if m:
            return m.group(1)
    if "time" in el_lower or "time" in task_lower:
        m = re.search(r'(\d{1,2}:\d{2})', task_desc)
        if m:
            return m.group(1)
    matches = re.findall(r"['\"]([^'\"]+)['\"]", task_desc)
    if matches:
        return matches[0]
    words = task_desc.strip().split()
    return words[-1] if words else "test"


# ═══════════════════════════════════════════════════════════════════════════════
# ACTION CONVERTER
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
            fill_text = _extract_fill_text(task_desc, name, planner_fill_text, goal_fields,
                                           elements=elements, element_idx=element_idx)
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
# WAYPOINT DETECTION (v13 — 5 types)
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
    curr_buttons = [el for el in curr_elements if el["role"] in ("button", "link")]
    prev_buttons = [el for el in prev_elements if el["role"] in ("button", "link")]
    if len(curr_buttons) > len(prev_buttons) + 1 and "dialog_appeared" not in achieved:
        new_wp.append("dialog_appeared")
    n_fills = sum(1 for a in action_history if 'fill(' in a)
    if n_fills >= 2 and "form_partial" not in achieved:
        new_wp.append("form_partial")
    n_clicks = sum(1 for a in action_history[-5:] if 'click(' in a)
    if n_clicks >= 3 and "multi_click" not in achieved:
        new_wp.append("multi_click")
    return new_wp


# ═══════════════════════════════════════════════════════════════════════════════
# EPISODE RUNNER (v13 reward system restored)
# ═══════════════════════════════════════════════════════════════════════════════

def run_episode(task_name, policy, planner, rf_cfg, env_cfg,
                llm_cfg, device, seed, episode_id=0) -> dict:
    max_steps = env_cfg.get("max_steps_per_episode", 20)
    dom_k = env_cfg.get("dom_candidates_k", 64)
    planner_freq = llm_cfg.get("planner_call_freq", 10)
    timeout_ms = env_cfg.get("step_timeout_s", 10) * 1000

    gym_id = f"browsergym/miniwob.{task_name}"
    env = gym.make(gym_id, headless=env_cfg.get("headless", True), timeout=timeout_ms)

    try:
        return _run_episode_inner(
            env, task_name, policy, planner, rf_cfg, env_cfg,
            llm_cfg, device, seed, episode_id,
            max_steps, dom_k, planner_freq,
        )
    except Exception as e:
        logger.warning(f"[Worker] ERROR: {task_name}: {e}")
        return {
            "transitions": [], "total_reward": -0.1,
            "success": False, "n_steps": 0,
            "value_variance": 0.0, "task_id": task_name,
            "action_history": [],
        }
    finally:
        try:
            env.close()
        except Exception:
            pass


def _run_episode_inner(env, task_name, policy, planner, rf_cfg, env_cfg,
                       llm_cfg, device, seed, episode_id,
                       max_steps, dom_k, planner_freq) -> dict:

    # v22: RewardFusion ENABLED (this is the key v13 difference)
    reward_fusion = RewardFusion(rf_cfg, disabled=False)
    reward_fusion.reset()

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
        bg_elements = _extract_bg_elements(obs, max_elements=dom_k)[:32]
        dom_texts = [el["text"] for el in bg_elements] or ["[empty page]"]
        dom_text_str = "\n".join(dom_texts[:32])

        if step % planner_freq == 0:
            with _planner_lock:
                plan = planner.plan(
                    task_desc=task_desc, dom_text=dom_text_str,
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
            act_out, bg_elements, dom_texts, task_desc, planner_fill_text, goal_fields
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

        # ── v22: DENSE REWARD (restored from v13) ──────────────────────────
        # 1. ORM score: only at terminal step
        if done:
            global_reward = task_info.get("REWARD_GLOBAL", bg_reward)
            orm_score = float(max(0.0, min(1.0, global_reward)))
        else:
            orm_score = 0.0

        # 2. DOM verification: step-level progress signal
        next_elements = _extract_bg_elements(next_obs, max_elements=dom_k)[:32] if not done else bg_elements
        last_error = next_obs.get("last_action_error", "") if not done else ""

        if done and success:
            dom_progress = 1.0
        elif done and not success:
            dom_progress = -0.1
        elif last_error:
            dom_progress = -0.02  # Penalty for invalid actions
        elif bg_action == "noop()":
            dom_progress = -0.02  # Penalty for doing nothing
        else:
            dom_progress = -0.005  # Small step cost (NOT positive — would reward stalling)

        verify_result = VerifyResult(
            r_dom=dom_progress if not (done and success) else 0.0,
            success=success,
            passed=["task_success"] if success else (["dom_changed"] if dom_progress > 0 else []),
            failed=[] if success else ["task_success"],
        )

        # 3. Waypoint detection
        auto_waypoints = _detect_waypoints(
            bg_action, action_history, prev_elements, next_elements, achieved_waypoints
        )
        achieved_waypoints.update(auto_waypoints)

        # 4. Fuse rewards
        reward_comp = reward_fusion.compute(
            verify_result=verify_result, orm_score=orm_score,
            action_text=bg_action[:60], action_history=action_history,
            waypoints_achieved=auto_waypoints,
            is_timeout=truncated and not terminated,
        )
        step_reward = reward_comp.total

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
            "episode_id": episode_id,
            "task_id": task_name,
        })

        prev_elements = bg_elements
        obs = next_obs
        if done:
            break

    return {
        "transitions": transitions, "total_reward": total_reward,
        "success": success, "n_steps": len(transitions),
        "value_variance": float(np.var(values)) if values else 0.0,
        "task_id": task_name, "action_history": action_history,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# EPISODE COLLECTION
# ═══════════════════════════════════════════════════════════════════════════════

def collect_episodes(tasks, policy, planner, cfg, device, base_seed, episode_id_start=0):
    """Collect episodes — parallel if >1 task, sequential otherwise.
    Each episode is wrapped with a timeout to prevent indefinite hangs.

    v22p FD-leak fix: parallel path uses a PERSISTENT WorkerPool (workers spawned
    once at the first call, reused across all iterations).  The old code spawned 4
    new processes per iteration; after 220 iterations that left 880 processes with
    leaked Playwright FDs until the kernel FD limit was exhausted.
    """
    import signal

    n = len(tasks)
    if n > 1:
        try:
            from parallel_collect import collect_episodes_parallel
            return collect_episodes_parallel(
                tasks=tasks, policy=policy, planner=planner,
                cfg=cfg, device=device, base_seed=base_seed,
                episode_id_start=episode_id_start,
            )
        except ImportError:
            logger.warning("parallel_collect.py not found, falling back to sequential")
        except Exception as e:
            logger.warning(f"Parallel collection failed: {e}, falling back to sequential")

    # Sequential fallback with per-episode timeout
    env_cfg = cfg["env"]
    rf_cfg = cfg["reward"]
    llm_cfg = cfg.get("llm", {})
    episode_timeout = env_cfg.get("max_steps_per_episode", 20) * env_cfg.get("step_timeout_s", 10) + 30
    results = []
    for i, task in enumerate(tasks):
        try:
            # Alarm-based timeout (Linux only) to catch browser deadlocks
            old_handler = None
            try:
                def _timeout_handler(signum, frame):
                    raise TimeoutError(f"Episode timed out after {episode_timeout}s")
                old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
                signal.alarm(episode_timeout)
            except (AttributeError, ValueError):
                pass  # Windows or non-main thread — skip alarm

            result = run_episode(
                task.task_id, policy, planner, rf_cfg, env_cfg, llm_cfg,
                device, base_seed + i, episode_id=episode_id_start + i,
            )
            results.append(result)
        except TimeoutError as e:
            logger.warning(f"Episode TIMEOUT [{task.task_id}]: {e}")
            results.append({
                "transitions": [], "total_reward": -0.2,
                "success": False, "n_steps": 0,
                "value_variance": 0.0, "task_id": task.task_id,
                "action_history": [],
            })
        except Exception as e:
            logger.warning(f"Episode failed [{task.task_id}]: {e}")
        finally:
            try:
                signal.alarm(0)  # Cancel alarm
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
            except (AttributeError, ValueError, NameError):
                pass
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# PER-EPISODE GAE (v21 bugfix — kept)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_gae_per_episode(transitions, gamma, lam):
    episodes = defaultdict(list)
    episode_order = []
    for i, t in enumerate(transitions):
        ep_id = t.get("episode_id", 0)
        episodes[ep_id].append((i, t))
        if ep_id not in episode_order:
            episode_order.append(ep_id)

    returns = [0.0] * len(transitions)
    advantages = [0.0] * len(transitions)

    for ep_id in episode_order:
        ep = episodes[ep_id]
        gae = 0.0
        for t_local in reversed(range(len(ep))):
            orig_idx, trans = ep[t_local]
            value = trans["value"]
            reward = trans["reward"]
            done = trans["done"]
            next_value = ep[t_local + 1][1]["value"] if t_local + 1 < len(ep) else 0.0
            mask = 1.0 - float(done)
            delta = reward + gamma * next_value * mask - value
            gae = delta + gamma * lam * mask * gae
            advantages[orig_idx] = gae
            returns[orig_idx] = gae + value

    return returns, advantages


# ═══════════════════════════════════════════════════════════════════════════════
# PPO UPDATE (v13 structure + v21 fixes)
# ═══════════════════════════════════════════════════════════════════════════════

def ppo_update(policy, optimizer, transitions, cfg, device,
               entropy_coeff=None, popart=None, sil_buffer=None,
               sft_ref_policy=None) -> dict:
    ppo_cfg = cfg["ppo"]
    n_action_types = cfg["executor"].get("n_action_types", 4)
    ent_coeff = entropy_coeff if entropy_coeff is not None else ppo_cfg["entropy_coeff"]
    kl_coeff = ppo_cfg.get("kl_coeff", 0.05)

    # v21 fix: per-episode GAE
    gamma = ppo_cfg["gamma"]
    lam = ppo_cfg["gae_lambda"]
    returns, advantages = compute_gae_per_episode(transitions, gamma, lam)

    # PopArt normalization (global stats, not per-task)
    if popart is not None:
        all_raw = np.array(returns)
        normalized_returns = [
            popart.normalize(torch.tensor(r, dtype=torch.float32), "global").item()
            for r in returns
        ]
        if len(all_raw) >= 5:
            popart.update_stats("global", all_raw)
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

    total_pl, total_vl, total_ent, total_kl = 0.0, 0.0, 0.0, 0.0
    n_updates = 0
    mb = ppo_cfg["mini_batch_size"]

    policy.train()

    for epoch in range(ppo_cfg["ppo_epochs"]):
        idx = torch.randperm(len(transitions))
        for start in range(0, len(transitions), mb):
            batch = idx[start:start + mb]
            if len(batch) < 2:
                continue
            losses = []
            for i in batch:
                i = i.item()
                t = transitions[i]
                n_elems = len(t["dom_texts"])
                safe_elem = elem_idxs[i].clamp(0, max(0, n_elems - 1))

                # v22: hidden=None (v13 style — simpler, more stable)
                ev = policy.evaluate_actions(
                    t["dom_texts"], t["subgoal_text"],
                    act_types[i], safe_elem, hidden=None,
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

                # v22: KL = 0.05 (present but weak, v21 had 0.15)
                kl_loss = torch.tensor(0.0, device=device)
                if sft_ref_policy is not None and kl_coeff > 0:
                    with torch.no_grad():
                        ref_ev = sft_ref_policy.evaluate_actions(
                            t["dom_texts"], t["subgoal_text"],
                            act_types[i], safe_elem, hidden=None,
                        )
                    kl_loss = (ref_ev["log_prob"] - ev["log_prob"]).clamp(min=0) * kl_coeff

                losses.append(pl + vl + ent + kl_loss)
                total_pl += pl.item()
                total_vl += vl.item()
                total_ent += ev["entropy"].item()
                total_kl += kl_loss.item()
                n_updates += 1

            if losses:
                optimizer.zero_grad()
                torch.stack(losses).mean().backward()
                nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg["max_grad_norm"])
                optimizer.step()

    # ── SIL: SEPARATE optimizer.step (v13 style — stronger than integrated) ──
    if sil_buffer is not None and len(sil_buffer) > 0:
        sil_samples = sil_buffer.sample(min(mb * 2, len(sil_buffer)))
        sil_losses = []
        for t in sil_samples:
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
            sil_losses.append(-ev["log_prob"] * min(ret, 1.0) * 0.3)

        if sil_losses:
            optimizer.zero_grad()
            torch.stack(sil_losses).mean().backward()
            nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg["max_grad_norm"])
            optimizer.step()

    n = max(1, n_updates)
    return {
        "policy_loss": total_pl / n, "value_loss": total_vl / n,
        "entropy": total_ent / n, "kl": total_kl / n,
        "n_ppo_updates": n_updates, "n_sil": len(sil_buffer) if sil_buffer else 0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PER-TASK TRACKER
# ═══════════════════════════════════════════════════════════════════════════════

class TaskSuccessTracker:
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
        return {tid: (sum(h) / max(len(h), 1), len(h))
                for tid, h in self._history.items()}

    def overall_sr(self) -> float:
        all_r = [s for h in self._history.values() for s in h[-self._window:]]
        return sum(all_r) / max(len(all_r), 1)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

@hydra.main(config_path="config", config_name="default", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logger.info("=" * 60)
    logger.info("WebAgent-RL+ v22p | v13 rewards + v21 fixes + parallel browsers")
    logger.info("=" * 60)

    set_global_seed(cfg.seed)
    config = OmegaConf.to_container(cfg, resolve=True)

    # ── Graceful shutdown on SIGINT / SIGTERM (docker stop / Ctrl-C) ─────────
    def _on_signal(signum, frame):
        logger.info(f"Signal {signum} received — shutting down worker pool")
        try:
            from parallel_collect import _global_pool
            if _global_pool is not None:
                _global_pool.shutdown(timeout=8.0)
        except Exception:
            pass
        raise SystemExit(0)

    try:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT,  _on_signal)
    except (ValueError, OSError):
        pass  # Not in main thread (hydra multirun) — skip

    run_name = config.get("run_name", None)
    if run_name is None:
        parts = []
        if not config.get("use_curriculum", True): parts.append("no_curr")
        if not config.get("use_reward_fusion", True): parts.append("no_rf")
        if not config.get("use_hierarchy", True): parts.append("no_hier")
        if not parts: parts = ["full"]
        run_name = "_".join(parts) + f"_s{cfg.seed}"

    logger.info(f"Run: {run_name} | seed={cfg.seed}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_mode = config["executor"].get("encoder_mode", "simple")
    logger.info(f"Device: {device} | Encoder: {encoder_mode}")

    # ── Policy ──────────────────────────────────────────────────────────────
    policy = ExecutorPolicy(
        hidden_dim=config["executor"].get("hidden_dim", 256),
        n_action_types=config["executor"].get("n_action_types", 4),
        encoder_mode=encoder_mode,
    ).to(device)

    planner = build_planner(config.get("llm", {}), use_llm=bool(cfg.use_llm))

    # ── SFT checkpoint ──────────────────────────────────────────────────────
    sft_ckpt = config.get("sft_checkpoint", None)
    sft_ref_policy = None
    if sft_ckpt and os.path.exists(sft_ckpt):
        logger.info(f"Loading SFT: {sft_ckpt}")
        state = torch.load(sft_ckpt, map_location=device)
        if isinstance(state, dict) and "policy_state_dict" in state:
            state = state["policy_state_dict"]
        policy.load_state_dict(state, strict=False)

        # KL reference — lightweight (shared backbone)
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
        logger.info("SFT loaded + KL ref (shared DeBERTa)")

    # ── v22: Single optimizer, higher LR (v13 style) ────────────────────────
    lr = config["ppo"]["learning_rate"]
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    logger.info(f"Optimizer: single Adam, lr={lr:.2e}")

    # ── PopArt ──────────────────────────────────────────────────────────────
    popart_cfg = config.get("popart", {})
    popart = PopArt(
        n_tasks=popart_cfg.get("n_tasks", len(ALL_TASKS)),
        value_linear=policy.value_net[-1],
        beta=popart_cfg.get("beta", 3e-4),
    )

    # ── Task sampler ────────────────────────────────────────────────────────
    task_pool = build_task_pool()
    task_sampler = TaskSampler(
        config=config["curriculum"], task_pool=task_pool,
        disable_curriculum=not config.get("use_curriculum", True),
    )

    # ── Training params ─────────────────────────────────────────────────────
    total_steps = config["ppo"]["total_env_steps"]
    rollout_size = config["ppo"]["rollout_size"]
    ckpt_freq = config["ppo"]["checkpoint_every_n_iters"]
    entropy_start = config["ppo"].get("entropy_coeff", 0.20)
    entropy_end = config["ppo"].get("entropy_coeff_end", 0.02)

    logger.info(f"Entropy: {entropy_start} → {entropy_end}")
    logger.info(f"KL coeff: {config['ppo'].get('kl_coeff', 0.05)}")
    logger.info(f"PPO: lr={lr}, clip={config['ppo']['clip_epsilon']}, "
                f"gamma={config['ppo']['gamma']}, epochs={config['ppo']['ppo_epochs']}, "
                f"rollout={rollout_size}")
    logger.info(f"RewardFusion: ENABLED (w_orm={config['reward']['w_orm']}, "
                f"w_dom={config['reward']['w_dom']}, w_wp={config['reward']['w_waypoint']})")

    ckpt_dir = os.path.join(config["ppo"].get("checkpoint_dir", "checkpoints"), run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # CSV logging (append if resuming, write if fresh)
    metrics_path = os.path.join("outputs", f"{run_name}.csv")
    csv_exists = os.path.exists(metrics_path)
    mf = open(metrics_path, "a" if csv_exists else "w", newline="")
    mw = csv.writer(mf)
    if not csv_exists:
        mw.writerow(["iteration", "env_steps", "reward", "success_pct",
                     "policy_loss", "value_loss", "entropy", "kl",
                     "task", "phase", "overall_sr"])
    mf.flush()

    # ── Phase setup ─────────────────────────────────────────────────────────
    PHASE_TASKS = {
        1: set(EASY_TASKS),
        2: set(EASY_TASKS) | set(MEDIUM_TASKS),
        3: set(EASY_TASKS) | set(MEDIUM_TASKS) | set(HARD_TASKS),
    }
    max_phase = max(ph for ph, t in PHASE_TASKS.items() if t)
    curriculum_phase = 1
    phase_sr_threshold = {1: 0.65, 2: 0.40, 3: 0.25}
    phase_min_episodes = 60
    rolling_successes = []
    rolling_episode_count = 0

    n_active = len(EASY_TASKS) + len(MEDIUM_TASKS) + len(HARD_TASKS)
    logger.info(f"Phases: {max_phase} ({len(EASY_TASKS)}E+{len(MEDIUM_TASKS)}M"
                f"+{len(HARD_TASKS)}H = {n_active}), {len(EXCLUDED_TASKS)} excluded")

    # ── Buffers & state ─────────────────────────────────────────────────────
    buffer = []
    sil_replay = SILReplayBuffer(max_size=2000)
    task_tracker = TaskSuccessTracker(window=50)
    mastered_tasks = set()  # tasks with ≥95% SR are removed from sampling
    MASTERY_THRESHOLD = 0.95
    MASTERY_MIN_EPISODES = 30
    env_steps = 0
    iteration = 0
    episode_id_counter = 0
    episode_rewards = []
    episode_successes = []
    best_sr = 0.0
    best_iter = 0

    # ── Resume from checkpoint if available ──────────────────────────────
    latest_ckpt = os.path.join(ckpt_dir, "latest.pt")
    if os.path.exists(latest_ckpt):
        logger.info(f"Resuming from {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location=device)
        if "policy_state_dict" in ckpt:
            policy.load_state_dict(ckpt["policy_state_dict"], strict=False)
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as e:
                logger.warning(f"Could not load optimizer state: {e}")
        iteration = ckpt.get("iteration", 0)
        env_steps = ckpt.get("env_steps", 0)
        curriculum_phase = ckpt.get("curriculum_phase", 1)
        best_sr = ckpt.get("best_sr", 0.0)
        best_iter = ckpt.get("best_iter", 0)

        # v23: allow forcing phase via config (e.g. force_phase=1 to redo phase 1)
        force_phase = config.get("force_phase", None)
        if force_phase is not None and force_phase != curriculum_phase:
            logger.info(f"FORCE PHASE: {curriculum_phase} → {force_phase} (from config)")
            curriculum_phase = int(force_phase)

        # Update SFT ref policy to match resumed state
        if sft_ref_policy is not None:
            state = torch.load(sft_ckpt, map_location=device)
            if isinstance(state, dict) and "policy_state_dict" in state:
                state = state["policy_state_dict"]
            sft_ref_policy.load_state_dict(state, strict=False)
        logger.info(f"Resumed: iter={iteration}, steps={env_steps}, phase={curriculum_phase}, "
                    f"best={best_sr*100:.1f}%@{best_iter}")
    else:
        logger.info("No checkpoint found — starting fresh")

    n_par = config.get("n_parallel_envs", 1)
    logger.info(f"Training | steps={total_steps} | rollout={rollout_size} | "
                f"parallel={'YES ('+str(n_par)+' workers)' if n_par > 1 else 'NO (sequential)'}")

    while env_steps < total_steps:

         # ── Task selection: N episodes per iteration ────────────────────
        n_collect = config.get("n_parallel_envs", 1)
        allowed = PHASE_TASKS.get(curriculum_phase, set())
        pool = [t for t in task_sampler._tasks.values()
                if t.task_id in allowed and t.task_id not in mastered_tasks]

        tasks = []
        if pool:
            for _ in range(n_collect):
                weights = np.array([task_sampler._compute_weight(t.task_id) for t in pool])
                weights = np.clip(weights, 1e-6, None)
                weights /= weights.sum()
                idx = np.random.choice(len(pool), p=weights)
                tasks.append(pool[idx])
        else:
            tasks = task_sampler.sample(n=n_collect)

        # ── Collect ──────────────────────────────────────────────────────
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

            # Check if task reached mastery (≥95% SR with enough episodes)
            if task_id not in mastered_tasks:
                sr_val, n_eps = task_tracker.get_all_sr().get(task_id, (0.0, 0))
                if n_eps >= MASTERY_MIN_EPISODES and sr_val >= MASTERY_THRESHOLD:
                    mastered_tasks.add(task_id)
                    logger.info(f"★ MASTERED: {task_id} ({sr_val*100:.0f}% SR, {n_eps} eps) — removed from sampling")

            # SIL: store successful trajectories with computed returns (copy to avoid mutation)
            if result["success"] and result["transitions"]:
                gamma_sil = config["ppo"]["gamma"]
                running_ret = 0.0
                sil_trans = []
                for t_sil in reversed(result["transitions"]):
                    running_ret = t_sil["reward"] + gamma_sil * running_ret
                    t_copy = dict(t_sil)
                    t_copy["return"] = running_ret
                    sil_trans.insert(0, t_copy)
                sil_replay.add(sil_trans)

            planner.add_exemplar(task_id, result.get("action_history", []), result["success"])
            task_sampler.update(EpisodeStats(
                task_id=task_id, success=result["success"],
                n_steps=result["n_steps"], total_reward=result["total_reward"],
                value_variance=result["value_variance"],
            ))

            rolling_successes.append(float(result["success"]))
            rolling_episode_count += 1
            if len(rolling_successes) > 80:
                rolling_successes = rolling_successes[-80:]

        # ── Phase transition ─────────────────────────────────────────────
        GUARD_SKIP = {"login-user"}
        min_per_task_sr = 0.0
        min_per_task_eps = 10
        if (rolling_episode_count >= phase_min_episodes
                and curriculum_phase < max_phase
                and len(rolling_successes) >= 40):

            # Effective SR: mastered tasks count as 100%
            phase_tasks_list = PHASE_TASKS.get(curriculum_phase, set())
            n_mastered_in_phase = len(mastered_tasks & phase_tasks_list)
            n_total_in_phase = len(phase_tasks_list)
            n_active_in_phase = n_total_in_phase - n_mastered_in_phase

            if n_active_in_phase > 0 and len(rolling_successes) > 0:
                active_sr = sum(rolling_successes) / len(rolling_successes)
                # Weighted average: mastered=1.0, active=rolling_sr
                effective_sr = (n_mastered_in_phase * 1.0 + n_active_in_phase * active_sr) / n_total_in_phase
            else:
                effective_sr = 1.0  # all mastered

            threshold = phase_sr_threshold.get(curriculum_phase, 0.35)

            all_sr = task_tracker.get_all_sr()
            lagging_tasks = []
            for tid in phase_tasks_list:
                if tid in GUARD_SKIP or tid in mastered_tasks:
                    continue
                sr, n_eps = all_sr.get(tid, (0.0, 0))
                if n_eps >= min_per_task_eps and sr < min_per_task_sr:
                    lagging_tasks.append(f"{tid}={sr*100:.0f}%")
                elif n_eps < min_per_task_eps:
                    lagging_tasks.append(f"{tid}=({n_eps}eps)")

            if effective_sr >= threshold and not lagging_tasks:
                old_phase = curriculum_phase
                curriculum_phase += 1
                rolling_successes.clear()
                rolling_episode_count = 0
                logger.info(f"=== PHASE {old_phase} → {curriculum_phase} === "
                           f"(eff_SR={effective_sr*100:.0f}% >= {threshold*100}%, "
                           f"{n_mastered_in_phase} mastered) "
                           f"Tasks: {sorted(PHASE_TASKS[curriculum_phase])}")
            elif effective_sr >= threshold and lagging_tasks:
                logger.info(f"Phase {curriculum_phase} eff_SR={effective_sr*100:.0f}% "
                           f"meets threshold but lagging: {', '.join(lagging_tasks)}")

        # ── PPO update ───────────────────────────────────────────────────
        if len(buffer) >= rollout_size:
            progress = min(1.0, env_steps / total_steps)
            ent_c = entropy_start + (entropy_end - entropy_start) * progress

            ppo_batch = buffer[:rollout_size]
            metrics = ppo_update(
                policy, optimizer, ppo_batch, config, device,
                entropy_coeff=ent_c, popart=popart, sil_buffer=sil_replay,
                sft_ref_policy=sft_ref_policy,
            )
            buffer = buffer[rollout_size:]
            iteration += 1

            # Logging
            cur_r = np.mean([r["total_reward"] for r in results]) if results else 0.0
            cur_s = np.mean([float(r["success"]) for r in results]) * 100 if results else 0.0
            last_tasks = ",".join(r["task_id"] for r in results[-3:])
            overall_sr = task_tracker.overall_sr()

            if overall_sr > best_sr:
                best_sr = overall_sr
                best_iter = iteration
                torch.save({
                    "iteration": iteration,
                    "policy_state_dict": policy.state_dict(),
                    "best_sr": best_sr,
                }, os.path.join(ckpt_dir, "best.pt"))

            # NOTE: Rollback removed — best_sr is set at iter 1-3 (SFT baseline),
            # PPO naturally dips during exploration before improving.
            # Rollback kept resetting to SFT → no learning.

            logger.info(
                f"[Iter {iteration:4d}] steps={env_steps:6d} | "
                f"r={cur_r:+.3f} | sr={cur_s:.0f}% | overall={overall_sr*100:.1f}% | "
                f"pl={metrics['policy_loss']:.4f} | vl={metrics['value_loss']:.4f} | "
                f"ent={metrics['entropy']:.3f} | kl={metrics['kl']:.4f} | "
                f"ph={curriculum_phase} | tasks={last_tasks} | best={best_sr*100:.1f}%@{best_iter}"
            )
            mw.writerow([iteration, env_steps, f"{cur_r:.4f}", f"{cur_s:.2f}",
                         f"{metrics['policy_loss']:.4f}", f"{metrics['value_loss']:.4f}",
                         f"{metrics['entropy']:.4f}", f"{metrics['kl']:.4f}",
                         last_tasks, curriculum_phase, f"{overall_sr:.4f}"])
            mf.flush()

            # Per-task report
            if iteration % 25 == 0:
                all_sr = task_tracker.get_all_sr()
                logger.info(f"--- Per-task SR (iter {iteration}) ---")
                for tid, (sr, n) in sorted(all_sr.items(), key=lambda x: -x[1][0]):
                    if n > 0:
                        tag = " ★" if tid in mastered_tasks else ""
                        logger.info(f"  {tid:25s}: {sr*100:5.1f}% ({n} eps){tag}")
                if mastered_tasks:
                    logger.info(f"  Mastered: {len(mastered_tasks)} tasks — {sorted(mastered_tasks)}")

            # Checkpoint: latest.pt EVERY iteration (crash recovery)
            latest_data = {
                "iteration": iteration, "env_steps": env_steps,
                "policy_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "curriculum_phase": curriculum_phase,
                "best_sr": best_sr, "best_iter": best_iter,
            }
            torch.save(latest_data, os.path.join(ckpt_dir, "latest.pt"))

            # Numbered checkpoint every ckpt_freq iterations
            if iteration % ckpt_freq == 0:
                ckpt_path = os.path.join(ckpt_dir, f"iter_{iteration:05d}.pt")
                torch.save(latest_data, ckpt_path)
                logger.info(f"Checkpoint saved: {ckpt_path}")

    # Final
    final_path = os.path.join(ckpt_dir, f"policy_{run_name}_final.pt")
    torch.save({"policy_state_dict": policy.state_dict(),
                "best_sr": best_sr, "best_iter": best_iter}, final_path)
    mf.close()
    final_sr = np.mean(episode_successes[-50:]) * 100 if episode_successes else 0
    logger.info(f"Done. Final SR: {final_sr:.1f}% | Best: {best_sr*100:.1f}% @ iter {best_iter}")

    # Graceful shutdown of persistent worker pool (releases Playwright FDs)
    try:
        from parallel_collect import _global_pool
        if _global_pool is not None:
            logger.info("Shutting down WorkerPool ...")
            _global_pool.shutdown()
    except Exception:
        pass


if __name__ == "__main__":
    main()
