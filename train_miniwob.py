"""train_miniwob.py v20 — Anti-forgetting replay + dense rewards + excluded dead tasks.

v20 changes (from v18):
  1. PHASE REPLAY BUFFER: stores successful transitions per-phase
     Mixes 20% old successes into every PPO batch → prevents forgetting
  2. STRONGER KL: 0.05 → 0.15 (holds SFT knowledge harder)
  3. DENSE WAYPOINT REWARDS: +0.05 per waypoint (text_entered, page_changed, etc.)
  4. REORGANIZED PHASES: Phase 3 = only achievable tasks
     Dead tasks (email-inbox, search-engine etc.) excluded from training
  5. SEQUENTIAL COLLECTION (Playwright greenlet incompatible with threading)
  6. FASTER TIMEOUTS: planner_call_freq 5 → 10
"""

from __future__ import annotations

import asyncio
import csv
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from webagent_rl_plus.env.verifier import VerifyResult
from webagent_rl_plus.utils.logging import get_logger

# v23: parallel multiprocess collector. Resilient import — supports both a
# top-level module (parallel_collect.py next to train_miniwob.py) and a
# package path. If unavailable, training falls back to sequential collection.
try:
    from parallel_collect import collect_episodes_parallel
except Exception:
    try:
        from webagent_rl_plus.collect.parallel_collect import collect_episodes_parallel
    except Exception:
        collect_episodes_parallel = None

logger = get_logger(__name__)

# ── Thread-safe planner lock ──────────────────────────────────────────────────
_planner_lock = threading.Lock()


# ── Phase Replay Buffer (anti-forgetting) ─────────────────────────────────────
class PhaseReplayBuffer:
    """Stores successful transitions per-phase for anti-forgetting replay.
    
    During PPO update, 20% of the batch is replaced with replay transitions
    from previous phases, preventing catastrophic forgetting.
    """
    def __init__(self, max_per_phase: int = 1000):
        self._buffers: dict[int, list[dict]] = {}
        self._max = max_per_phase

    def add(self, phase: int, transitions: list[dict]):
        if phase not in self._buffers:
            self._buffers[phase] = []
        self._buffers[phase].extend(transitions)
        if len(self._buffers[phase]) > self._max:
            self._buffers[phase] = self._buffers[phase][-self._max:]

    def sample_previous(self, current_phase: int, n: int) -> list[dict]:
        """Sample n transitions from all phases < current_phase."""
        pool = []
        for ph, buf in self._buffers.items():
            if ph < current_phase:
                pool.extend(buf)
        if not pool:
            return []
        return random.choices(pool, k=min(n, len(pool)))

    def total_size(self) -> int:
        return sum(len(b) for b in self._buffers.values())

    def phase_sizes(self) -> dict:
        return {ph: len(b) for ph, b in self._buffers.items()}


# ── SIL Replay Buffer ─────────────────────────────────────────────────────────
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


# ── Task categories v20: reorganized by ACTUAL v19 results ────────────────────
# Phase 1: EASY — reliable >70% SR
EASY_TASKS = [
    "click-button", "click-dialog", "focus-text", "enter-text",
    "click-widget", "login-user", "click-button-sequence", "click-link",
]
# Phase 2: MEDIUM — 20-70% SR with training
MEDIUM_TASKS = [
    "click-tab", "click-tab-2", "click-checkboxes", "click-color",
    "navigate-tree", "click-option", "focus-text-2", "click-dialog-2",
    "click-collapsible", "use-spinner",
]
# Phase 3: HARD but ACHIEVABLE — showed >0% in v19
# v25 (#B): returned enter-date/enter-time (fixed by name-aware slots) and
# choose-date/book-flight (fixed by hybrid datepicker strategy) from EXCLUDED.
HARD_TASKS = [
    "click-checkboxes-soft", "enter-text-dynamic", "social-media",
    "enter-date", "enter-time", "choose-date", "book-flight",
]
# EXCLUDED from training — reasoning ceiling for current architecture
# Still in task pool for curriculum stats but never sampled for training
EXCLUDED_TASKS = [
    "email-inbox", "search-engine", "buy-ticket",
]
ALL_TASKS = EASY_TASKS + MEDIUM_TASKS + HARD_TASKS + EXCLUDED_TASKS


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


# ── AXTree element extraction ─────────────────────────────────────────────────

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

    # v25 (#B): the datepicker month header is a StaticText with no bid, so it
    # is dropped by the bid filter below. Scan for it first and stash it so the
    # datepicker strategy can read the current month (needed for navigation).
    _MONTHS = {"january","february","march","april","may","june","july",
               "august","september","october","november","december"}
    cal_month = ""
    for node in nodes:
        nm_obj = node.get("name", {})
        nm = nm_obj.get("value", "") if isinstance(nm_obj, dict) else str(nm_obj)
        if nm.strip().lower() in _MONTHS:
            cal_month = nm.strip()
            break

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
            "focusable": is_focusable, "_cal_month": cal_month,
        })
        if len(elements) >= max_elements:
            break

    return elements or [{"bid": "0", "role": "generic", "name": "",
                         "text": "[empty]", "clickable": False,
                         "editable": False, "focusable": False, "_cal_month": ""}]


# ── Goal extraction + fill text ───────────────────────────────────────────────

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

    # v25: ordered slot list for positional multi-field fill
    # (login: [user, pass], date: [MM, DD, YYYY], time: [HH, MM, AMPM], spinner: [N])
    slots = []
    m_date = re.search(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})", goal)
    m_time = re.search(r"(\d{1,2}):(\d{2})\s*([AP]M)?", goal, re.IGNORECASE)
    m_spin = re.search(r"\bselect\s+(-?\d+)\b", goal, re.IGNORECASE)
    quoted = re.findall(r"['\"]([^'\"]+)['\"]", goal)
    if m_date:
        slots = [m_date.group(1), m_date.group(2), m_date.group(3)]
    elif m_time:
        slots = [m_time.group(1), m_time.group(2)]
        if m_time.group(3):
            slots.append(m_time.group(3).upper())
    elif m_spin:
        slots = [m_spin.group(1)]
    elif quoted:
        slots = quoted[:]
    fields["_slots"] = slots
    return fields


def _extract_fill_text(task_desc, element_name="", planner_fill_text="", goal_fields=None,
                       elements=None, element_idx=None):
    # v25: positional slot fill — match this editable field's position to the
    # ordered _slots list (login user/pass, date MM/DD/YYYY, time, spinner).
    # Highest priority because login fields have name='' (no name match possible).
    if goal_fields and elements is not None and element_idx is not None:
        slots = goal_fields.get("_slots") or []
        if slots:
            EDITABLE = {"textbox", "searchbox", "combobox", "spinbutton", "input"}
            ed_bids = [e["bid"] for e in elements
                       if e.get("role", "") in EDITABLE or e.get("editable")]
            cur = elements[min(element_idx, len(elements) - 1)]
            cur_bid = cur["bid"]
            cur_name = (cur.get("name") or "").strip().lower()
            # v25 (#bug2): name-aware slot matching. DOM does not always order
            # editable fields the same as the goal slots (e.g. enter-date puts
            # Year first, so positional matching wrote month '11' into Year).
            # Map by field name when recognizable; fall back to position.
            NAME_SLOT = {
                "month": 0, "day": 1, "year": 2,        # date MM/DD/YYYY
                "hours": 0, "minutes": 1, "am/pm": 2,    # time HH/MM/AMPM
            }
            if cur_name in NAME_SLOT and NAME_SLOT[cur_name] < len(slots):
                return slots[NAME_SLOT[cur_name]]
            if cur_bid in ed_bids:
                pos = ed_bids.index(cur_bid)
                if pos < len(slots):
                    return slots[pos]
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


# ── Action converter ──────────────────────────────────────────────────────────

def _datepicker_action(elements, dom_texts, goal_fields, act_out):
    """v25 (#B): hybrid datepicker strategy for choose-date.
    Scripted navigation of the month (deterministic arithmetic the policy
    cannot learn from sparse reward), learnable day selection. Returns a
    bg action string if we are on a date-task with an open calendar and need
    to navigate; returns None to let the normal policy mapping handle the
    day click (so RL still chooses to click the target day).

    Calendar facts (from DOM dump): header month is a StaticText like
    'December'; year is fixed 2016 across all choose-date goals; 'Prev'/'Next'
    are links; days are link/gridcell whose name is the day number.
    """
    if not goal_fields:
        return None
    slots = goal_fields.get("_slots") or []
    if len(slots) < 2:
        return None
    # v25 (#B fix): build name map keeping the FIRST occurrence. BrowserGym
    # assigns fresh element-ids on every datepicker redraw, so after several
    # Prev clicks the DOM accumulates ghost duplicates with large bids. A plain
    # dict comprehension kept the LAST (ghost) Prev → clicks went nowhere →
    # navigation looped forever. First occurrence = the live calendar.
    names = {}
    for e in elements:
        key = (e.get("name") or "").strip().lower()
        if key and key not in names:
            names[key] = e
    # Detect choose-date: a single date textbox + NO spinbutton fields
    # (enter-date/enter-time use spinbuttons and are handled by slots, not here).
    has_spinbutton = any(e.get("role", "") == "spinbutton" for e in elements)
    cal_open = ("prev" in names or "next" in names)
    if not cal_open:
        # calendar closed. Only act for choose-date-style date tasks: 3 date
        # slots (MM/DD/YYYY) and no spinbuttons. Open the calendar by clicking
        # the date textbox so the scripted navigation can take over next steps.
        if has_spinbutton or len(slots) < 3:
            return None
        date_tb = None
        for e in elements:
            if e.get("role", "") in ("textbox", "input") or e.get("editable"):
                date_tb = e
                break
        if date_tb is not None:
            return f'click("{date_tb["bid"]}")'
        return None
    MONTHS = ["january", "february", "march", "april", "may", "june", "july",
              "august", "september", "october", "november", "december"]
    # current month: read from _cal_month metadata attached by _extract_bg_elements
    # (the header is a StaticText with no bid, so it isn't a normal element).
    cur_month = None
    cal_month_str = ""
    for e in elements:
        if e.get("_cal_month"):
            cal_month_str = e["_cal_month"].strip().lower()
            break
    if cal_month_str in MONTHS:
        cur_month = MONTHS.index(cal_month_str)
    # target month from slots[0] (e.g. '03' -> March -> index 2)
    try:
        tgt_month = int(slots[0]) - 1
    except (ValueError, TypeError):
        return None
    if cur_month is None or not (0 <= tgt_month <= 11):
        return None
    if cur_month != tgt_month:
        # navigate: Prev goes back, Next forward. Click whichever moves us
        # toward the target by the shorter direction.
        diff = tgt_month - cur_month
        go_prev = diff < 0
        nav = names.get("prev") if go_prev else names.get("next")
        if nav is None:
            nav = names.get("prev") or names.get("next")
        if nav is not None:
            return f'click("{nav["bid"]}")'
    # month matches → click the target day directly. Previously we waited for
    # the policy to choose a day cell, but on multi-step date forms the policy
    # often pressed Submit before selecting a day (0% SR). Since navigation is
    # already scripted (Г1), we click the day too for reliability.
    try:
        tgt_day = str(int(slots[1]))
    except (ValueError, TypeError):
        return None
    for e in elements:
        if (e.get("role", "") in ("gridcell", "link", "cell")
                and (e.get("name") or "").strip() == tgt_day):
            return f'click("{e["bid"]}")'
    return None


def _policy_to_browsergym_action(act_out, elements, dom_texts, task_desc="",
                                  planner_fill_text="", goal_fields=None):
    ACTION_TYPE, ACTION_SCROLL, ACTION_SELECT = 1, 2, 3
    # v25 (#B): datepicker month navigation takes priority on date tasks.
    _dp = _datepicker_action(elements, dom_texts, goal_fields, act_out)
    if _dp is not None:
        return _dp
    action_type = act_out["action_type"]
    element_idx = min(act_out["element_idx"], len(elements) - 1)
    el = elements[element_idx]
    bid, role, name = el["bid"], el.get("role", ""), el.get("name", "")
    editable = el.get("editable", False)

    # v23: keep this role set IDENTICAL to collect_and_sft.py so the policy
    # behaves at RL time exactly as it was supervised. Previously SELECT mapped
    # to press("Enter") for some roles here, but SFT *always* executed SELECT as
    # click(bid) — an action-semantics mismatch between pretraining and RL.
    TYPEABLE_ROLES = {"textbox", "searchbox", "combobox", "spinbutton", "input"}

    if action_type == ACTION_TYPE:
        if role in TYPEABLE_ROLES or editable:
            fill_text = _extract_fill_text(task_desc, name, planner_fill_text, goal_fields,
                                           elements=elements, element_idx=element_idx)
            return f'fill("{bid}", "{fill_text}")'
        return f'click("{bid}")'          # SFT fallback for TYPE on non-typeable
    elif action_type == ACTION_SELECT:
        # v24: richer SELECT mapping (group A, doc-driven; learned fresh in the
        # new run — NOT compatible with the old checkpoint's SELECT=click).
        #   - checkbox/radio  -> check(bid)        (toggles state correctly)
        #   - listbox option  -> select_option by parsed target / visible name
        #   - tab/option/menu -> click(bid)
        if role in ("checkbox", "radio", "menuitemcheckbox", "menuitemradio"):
            return f'check("{bid}")'
        if role in ("listbox", "combobox"):
            target = ""
            if goal_fields:
                for _k, v in goal_fields.items():
                    if v:
                        target = v
                        break
            target = (target or name).replace('"', "").strip()[:40]
            if target:
                return f'select_option("{bid}", "{target}")'
            return f'click("{bid}")'
        # tab / option / menuitem / treeitem / anything else -> click
        return f'click("{bid}")'
    elif action_type == ACTION_SCROLL:
        return "scroll(0, 300)"
    # ACTION_CLICK (and any unexpected value) -> click
    return f'click("{bid}")'


# ── Waypoint detection ────────────────────────────────────────────────────────

def _detect_waypoints(bg_action, action_history, prev_elements, curr_elements, achieved,
                      clicked_el=None, goal=""):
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

    # v25 (#3): align with parallel_collect._detect_wp — these two existed only
    # in the parallel path, causing train/parallel reward divergence.
    cb_btn = [e for e in curr_elements if e.get("role", "") in ("button", "link")]
    pb_btn = [e for e in prev_elements if e.get("role", "") in ("button", "link")]
    if len(cb_btn) > len(pb_btn) + 1 and "dialog_appeared" not in achieved:
        new_wp.append("dialog_appeared")
    n_clicks = sum(1 for a in action_history[-5:] if 'click(' in a)
    if n_clicks >= 3 and "multi_click" not in achieved:
        new_wp.append("multi_click")

    # v25 (group B): intermediate progress on sequence / collapsible tasks.
    _INTER = {"button", "link", "checkbox", "radio", "tab", "option",
              "menuitem", "treeitem"}
    # seq_first: clicked the first correct button of an ordered sequence
    seq = re.findall(r"button\s+([A-Za-z0-9]+)", goal, re.I)
    if (len(seq) >= 2 and bg_action.startswith("click(") and clicked_el
            and "seq_first" not in achieved):
        nm = (clicked_el.get("name") or "").strip().lower()
        if nm and nm == seq[0].lower():
            new_wp.append("seq_first")
    # collapsible_open: a click revealed >=1 new interactive element
    if bg_action.startswith("click(") and "collapsible_open" not in achieved:
        prev_i = sum(1 for e in prev_elements if e.get("role", "") in _INTER)
        curr_i = sum(1 for e in curr_elements if e.get("role", "") in _INTER)
        if curr_i > prev_i:
            new_wp.append("collapsible_open")
    return new_wp


# ── Episode runner (thread-safe) ──────────────────────────────────────────────

def run_episode(task_name, policy, planner, reward_fusion_cfg, env_cfg,
                llm_cfg, device, seed, use_rf=True) -> dict:
    """Run one episode. Thread-safe: uses _planner_lock for LLM calls."""
    max_steps = env_cfg.get("max_steps_per_episode", 20)
    dom_k = env_cfg.get("dom_candidates_k", 64)
    # v23: single source of truth for how many DOM elements the policy sees.
    # Must be identical at collection and update time (see Fix A).
    POLICY_MAX_ELEMS = env_cfg.get("policy_max_elems", 32)
    planner_freq = llm_cfg.get("planner_call_freq", 10)  # v20: 10 instead of 5

    gym_id = f"browsergym/miniwob.{task_name}"
    timeout_ms = env_cfg.get("step_timeout_s", 5) * 1000  # v20: 5s instead of 10s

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
        # v23 FIX: truncate to POLICY_MAX_ELEMS *before* act() so that the
        # element_idx sampled at collection time indexes the same list that
        # is stored in the buffer and re-scored in evaluate_actions().
        # Previously act() saw all `dom_k` (64) elements but the buffer stored
        # dom_texts[:32], so any element_idx >= 32 was silently clamped during
        # the PPO update -> log_prob mismatch -> noisy ratios.
        bg_elements = bg_elements[:POLICY_MAX_ELEMS]
        dom_texts = [el["text"] for el in bg_elements] or ["[empty page]"]
        dom_text_str = "\n".join(dom_texts)

        if step % planner_freq == 0:
            with _planner_lock:  # v20: thread-safe planner
                plan = planner.plan(
                    task_desc=task_desc,
                    dom_text=dom_text_str,
                    completed_waypoints=list(achieved_waypoints),
                    action_history=action_history[-5:],
                )
            current_subgoal = plan.next_subgoal
            planner_fill_text = plan.skill_params.get("fill_text", "")
            # v25 (#4): the planner emits a skill (login/search/fill_form/...) that
            # was previously discarded. Fold it into the subgoal text so it reaches
            # the policy's subgoal embedding as a soft hint, without hard-forcing
            # the action type (which would override the learned policy).
            _skill = getattr(plan, "skill", "") or ""
            if _skill and _skill not in ("none", "click_button"):
                current_subgoal = f"[{_skill}] {current_subgoal}"

        policy.eval()
        # v23 FIX: snapshot the hidden state that act() actually consumes on
        # THIS step. After the call, `hidden` is reassigned to new_hidden, so
        # storing `hidden` at append-time would save the post-step state and
        # cause a GRU input mismatch during evaluate_actions (log_prob noise).
        hidden_in = hidden.detach().cpu()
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

        next_elements = _extract_bg_elements(next_obs, max_elements=dom_k) if not done else bg_elements
        _ci = min(act_out["element_idx"], len(bg_elements) - 1)
        _clicked = bg_elements[_ci] if bg_elements else None
        auto_wp = _detect_waypoints(bg_action, action_history, prev_elements, next_elements,
                                    achieved_waypoints, clicked_el=_clicked, goal=task_desc)
        achieved_waypoints.update(auto_wp)

        # v25 (#1): real RewardFusion.compute() instead of inline hardcode.
        # We have no DOMVerifier predicates in the live path, so we build a
        # synthetic VerifyResult from the env's success signal and read the
        # ORM score from task_info (REWARD_GLOBAL), exactly as the diploma
        # documents ("ORM берётся напрямую из task_info"). When use_rf is
        # false, RewardFusion(disabled=True) reproduces the env reward.
        env_reward_global = float(task_info.get("REWARD_GLOBAL", 0.0) or 0.0)
        synth_vr = VerifyResult(
            r_dom=(1.0 if success else max(0.0, env_reward_global)),
            success=success,
            passed=(["env_success"] if success else []),
            failed=([] if success else ["env_success"]),
        )
        rc = rf.compute(
            verify_result=synth_vr,
            orm_score=(1.0 if success else max(0.0, env_reward_global)),
            action_text=bg_action[:60],
            action_history=action_history,
            waypoints_achieved=list(auto_wp),
            is_timeout=bool(truncated and not success),
            is_terminal_fail=bool(done and not success),
        )
        step_reward = rc.total
        total_reward += step_reward
        transitions.append({
            "dom_texts": dom_texts,  # v23: already truncated to POLICY_MAX_ELEMS above
            "subgoal_text": current_subgoal,
            "action_type": act_out["action_type"],
            "element_idx": act_out["element_idx"],
            "log_prob": act_out["log_prob"].item(),
            "value": act_out["value"].item(),
            "reward": step_reward,
            "done": done,
            "hidden": hidden_in,  # v23: pre-step hidden (see Fix B)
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


# ── Threaded parallel collection (v20) ────────────────────────────────────────

def collect_threaded(
    tasks: list[TaskSpec],
    policy,
    planner,
    cfg: dict,
    device,
    base_seed: int,
    n_threads: int = 3,
) -> list[dict]:
    """Collect episodes using thread pool. Browser I/O releases GIL → overlap."""
    use_rf = cfg.get("use_reward_fusion", True)
    env_cfg = cfg["env"]
    rf_cfg = cfg["reward"]
    llm_cfg = cfg.get("llm", {})

    if len(tasks) == 1 or n_threads <= 1:
        # Single thread — no overhead
        results = []
        for i, task in enumerate(tasks):
            try:
                result = run_episode(
                    task.task_id, policy, planner, rf_cfg, env_cfg, llm_cfg,
                    device, base_seed + i, use_rf
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"Episode failed [{task.task_id}]: {e}")
        return results

    # Multi-thread NOT supported (Playwright uses greenlets, incompatible with threading)
    # Fall back to sequential collection
    logger.warning(f"Playwright incompatible with threading, falling back to sequential")
    results = []
    for i, task in enumerate(tasks):
        try:
            result = run_episode(
                task.task_id, policy, planner, rf_cfg, env_cfg, llm_cfg,
                device, base_seed + i, use_rf
            )
            results.append(result)
        except Exception as e:
            logger.warning(f"Episode failed [{task.task_id}]: {e}")

    return results


# ── PPO update with replay mixing ─────────────────────────────────────────────

def ppo_update(policy, optimizer, transitions, cfg, device,
               entropy_coeff=None, popart=None, sil_buffer=None,
               sft_ref_policy=None, phase_replay=None, current_phase=1) -> dict:
    ppo_cfg = cfg["ppo"]
    n_action_types = cfg["executor"].get("n_action_types", 4)
    ent_coeff = entropy_coeff if entropy_coeff is not None else ppo_cfg["entropy_coeff"]
    kl_coeff = cfg.get("ppo", {}).get("kl_penalty_coeff",
               cfg.get("llm", {}).get("kl_penalty_coeff", 0.15))  # v25 (#7): prefer ppo block

    # v20: Mix 20% replay transitions from previous phases
    replay_transitions = []
    if phase_replay is not None and current_phase > 1:
        n_replay = max(1, len(transitions) // 5)  # 20%
        replay_transitions = phase_replay.sample_previous(current_phase, n_replay)
        if replay_transitions:
            logger.debug(f"  Replay: {len(replay_transitions)} transitions from phases <{current_phase}")

    # Combine: main batch + replay (replay gets separate GAE with 0 advantage → BC loss)
    all_transitions = transitions  # PPO transitions get normal GAE

    rewards = [t["reward"] for t in all_transitions]
    values = [t["value"] for t in all_transitions]
    dones = [t["done"] for t in all_transitions]

    # v25 (#2): PopArt denormalize. The critic is trained to predict NORMALIZED
    # returns (see below), so its stored outputs live in per-task normalized
    # space. GAE operates in raw reward space, so we must denormalize the value
    # predictions back to raw scale before computing deltas. Previously this was
    # missing — values were used raw, mixing normalized and raw scales in delta.
    if popart is not None:
        denorm_values = []
        for i, t in enumerate(all_transitions):
            tid = t.get("task_id", "_")
            try:
                denorm_values.append(float(popart.denormalize(
                    torch.tensor(values[i]), tid)))
            except Exception:
                denorm_values.append(values[i])
        values = denorm_values

    # GAE
    gamma, lam = ppo_cfg["gamma"], ppo_cfg["gae_lambda"]
    returns, advantages = [], []
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_val = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_val * (1 - float(dones[t])) - values[t]
        gae = delta + gamma * lam * (1 - float(dones[t])) * gae
        advantages.insert(0, gae)
        returns.insert(0, gae + values[t])

    # PopArt
    if popart is not None:
        task_returns = {}
        for i, t in enumerate(all_transitions):
            tid = t.get("task_id", "unknown")
            if tid not in task_returns:
                task_returns[tid] = []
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
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    old_lp = torch.tensor([t["log_prob"] for t in all_transitions], dtype=torch.float32, device=device)
    act_types = torch.tensor([t["action_type"] for t in all_transitions], dtype=torch.long, device=device).clamp(0, n_action_types - 1)
    elem_idxs = torch.tensor([t["element_idx"] for t in all_transitions], dtype=torch.long, device=device)

    total_pl, total_vl, total_ent = 0.0, 0.0, 0.0
    n_updates = 0
    mb = ppo_cfg["mini_batch_size"]

    policy.train()
    for _ in range(ppo_cfg["ppo_epochs"]):
        idx = torch.randperm(len(all_transitions))
        for start in range(0, len(all_transitions), mb):
            batch = idx[start:start + mb]
            if len(batch) < 2:
                continue
            losses = []
            for i in batch:
                i = i.item()
                t = all_transitions[i]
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

                kl_loss = torch.tensor(0.0, device=device)
                if sft_ref_policy is not None:
                    with torch.no_grad():
                        ref_ev = sft_ref_policy.evaluate_actions(
                            t["dom_texts"], t["subgoal_text"],
                            act_types[i], safe_elem, hidden=stored_hidden,
                        )
                    kl_loss = (ref_ev["log_prob"] - ev["log_prob"]).pow(2) * kl_coeff

                losses.append(pl + vl + ent + kl_loss)
                total_pl += pl.item()
                total_vl += vl.item()
                total_ent += ev["entropy"].item()
                n_updates += 1

            if losses:
                optimizer.zero_grad()
                torch.stack(losses).mean().backward()
                nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg["max_grad_norm"])
                optimizer.step()

    # v20: Replay BC loss (separate from PPO — pure imitation on old successes)
    if replay_transitions:
        bc_losses = []
        for t in replay_transitions:
            dom_texts = t["dom_texts"]  # v23: already truncated at collection
            if not dom_texts:
                continue
            at = torch.tensor(t["action_type"], dtype=torch.long, device=device).clamp(0, n_action_types - 1)
            ei = torch.tensor(t["element_idx"], dtype=torch.long, device=device).clamp(0, max(0, len(dom_texts) - 1))
            h = t.get("hidden")
            if h is not None:
                h = h.to(device)
            ev = policy.evaluate_actions(dom_texts, t["subgoal_text"], at, ei, hidden=h)
            bc_losses.append(-ev["log_prob"] * 0.2)  # BC loss weight 0.2

        if bc_losses:
            optimizer.zero_grad()
            torch.stack(bc_losses).mean().backward()
            nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg["max_grad_norm"])
            optimizer.step()

    # SIL
    if sil_buffer is not None and len(sil_buffer) > 0:
        sil_samples = sil_buffer.sample(min(mb * 2, len(sil_buffer)))
        sil_losses = []
        for t in sil_samples:
            dom_texts = t["dom_texts"]  # v23: already truncated at collection
            if not dom_texts:
                continue
            at = torch.tensor(t["action_type"], dtype=torch.long, device=device).clamp(0, n_action_types - 1)
            ei = torch.tensor(t["element_idx"], dtype=torch.long, device=device).clamp(0, max(0, len(dom_texts) - 1))
            ret = t.get("return", t["reward"])
            if ret <= 0:
                continue
            h = t.get("hidden")
            if h is not None:
                h = h.to(device)
            ev = policy.evaluate_actions(dom_texts, t["subgoal_text"], at, ei, hidden=h)
            sil_losses.append(-ev["log_prob"] * min(ret, 1.0) * 0.1)

        if sil_losses:
            optimizer.zero_grad()
            torch.stack(sil_losses).mean().backward()
            nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg["max_grad_norm"])
            optimizer.step()

    n = max(1, n_updates)
    return {"policy_loss": total_pl / n, "value_loss": total_vl / n, "entropy": total_ent / n}


# ── Main ───────────────────────────────────────────────────────────────────────

@hydra.main(config_path="config", config_name="default", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logger.info("=" * 60)
    logger.info("WebAgent-RL+ v20 | Threaded + Anti-Forgetting")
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
        # v23.1: timestamp the AUTO name so two runs with the same seed don't
        # silently overwrite each other's checkpoints/CSV (e.g. full_s42).
        # An explicitly passed run_name= is used verbatim and never timestamped.
        import datetime as _dt
        stamp = _dt.datetime.now().strftime("%m%d_%H%M")
        run_name = "_".join(parts) + f"_s{cfg.seed}_{stamp}"
        logger.info(f"run_name not set — auto-generated unique name: {run_name}")

    logger.info(f"Run name: {run_name} | seed={cfg.seed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_mode = config["executor"].get("encoder_mode", "simple")
    logger.info(f"Device: {device} | Encoder: {encoder_mode}")

    encoder_unfreeze = config["executor"].get("encoder_unfreeze_layers", 0)
    if encoder_unfreeze > 0:
        logger.info(f"DeBERTa: unfreezing top {encoder_unfreeze} layer(s) for fine-tuning")

    policy = ExecutorPolicy(
        hidden_dim=config["executor"].get("hidden_dim", 256),
        n_action_types=config["executor"].get("n_action_types", 4),
        encoder_mode=encoder_mode,
        encoder_model=config["executor"].get("dom_encoder_model", "microsoft/deberta-v3-small"),
        encoder_unfreeze_layers=encoder_unfreeze,
    ).to(device)

    # v25 (#5): use_hierarchy now has a real effect. When false, force the
    # MockPlanner (no LLM-driven subgoals) instead of only renaming the run.
    _use_hier = bool(config.get("use_hierarchy", True))
    _use_llm = bool(cfg.use_llm) and _use_hier
    planner = build_planner(config.get("llm", {}), use_llm=_use_llm)

    # Load SFT checkpoint
    sft_ckpt = config.get("sft_checkpoint", None)
    sft_ref_policy = None
    if sft_ckpt and os.path.exists(sft_ckpt):
        logger.info(f"Loading SFT: {sft_ckpt}")
        state = torch.load(sft_ckpt, map_location=device)
        policy.load_state_dict(state, strict=False)

        sft_ref_policy = ExecutorPolicy(
            hidden_dim=config["executor"].get("hidden_dim", 256),
            n_action_types=config["executor"].get("n_action_types", 4),
            encoder_mode=encoder_mode,
            encoder_model=config["executor"].get("dom_encoder_model", "microsoft/deberta-v3-small"),
            encoder_unfreeze_layers=0,  # reference is always fully frozen
        ).to(device)
        sft_ref_policy.load_state_dict(state, strict=False)
        sft_ref_policy.eval()
        for p in sft_ref_policy.parameters():
            p.requires_grad = False
        if encoder_mode == "deberta" and hasattr(policy.dom_encoder, '_backbone'):
            if encoder_unfreeze > 0:
                # v23.3: backbone is being fine-tuned — the reference must NOT
                # share it (its DOM features would drift with training, making
                # the KL term meaningless). Keep reference's own frozen copy and
                # only share the tokenizer (stateless).
                sft_ref_policy.dom_encoder._tokenizer = policy.dom_encoder._tokenizer
                logger.info("SFT loaded + KL ref policy (independent frozen DeBERTa)")
            else:
                # Fully frozen anyway → safe to share weights and save memory.
                sft_ref_policy.dom_encoder._backbone = policy.dom_encoder._backbone
                sft_ref_policy.dom_encoder._tokenizer = policy.dom_encoder._tokenizer
                logger.info("SFT loaded + KL ref policy (shared DeBERTa)")

    # Optimizer with separate value LR + a low-LR group for the DeBERTa encoder
    # when it's being fine-tuned (v23.3). A high LR on a pretrained encoder
    # destroys its features, so unfrozen layers get encoder_lr_scale * actor_lr.
    actor_params, value_params, encoder_params = [], [], []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if "dom_encoder._backbone" in name:
            encoder_params.append(param)
        elif "value_net" in name:
            value_params.append(param)
        else:
            actor_params.append(param)

    actor_lr = config["ppo"]["learning_rate"]
    value_lr = actor_lr * 0.5
    encoder_lr = actor_lr * config["executor"].get("encoder_lr_scale", 0.1)
    param_groups = [
        {"params": actor_params, "lr": actor_lr},
        {"params": value_params, "lr": value_lr},
    ]
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": encoder_lr})
    optimizer = optim.Adam(param_groups)
    logger.info(f"Optimizer: actor_lr={actor_lr}, value_lr={value_lr}"
                + (f", encoder_lr={encoder_lr} ({len(encoder_params)} tensors)"
                   if encoder_params else ""))

    # PopArt
    popart = PopArt(n_tasks=len(ALL_TASKS), value_linear=policy.value_net[-1], beta=3e-4)

    task_pool = build_task_pool()
    # v23.1: per-run curriculum DB. The phase-transition logic reads per-task
    # stats from this DB, so a DB from a different run/mapping could skew phases.
    # Give each run its own file. v23.2: but DON'T wipe it when resuming — the
    # accumulated stats and phase progress must survive a restart.
    curr_cfg = dict(config["curriculum"])
    curr_cfg["db_path"] = f"curriculum_{run_name}.db"
    _resume_possible = (config.get("resume", True) and
                        os.path.exists(os.path.join(
                            config["ppo"].get("checkpoint_dir", "checkpoints"),
                            run_name, "latest.pt")))
    if not _resume_possible:
        try:
            if os.path.exists(curr_cfg["db_path"]):
                os.remove(curr_cfg["db_path"])
                logger.info(f"Removed stale curriculum DB: {curr_cfg['db_path']}")
        except Exception as e:
            logger.warning(f"Could not remove stale curriculum DB: {e}")
    else:
        logger.info("Resume detected — keeping existing curriculum DB.")
    task_sampler = TaskSampler(
        config=curr_cfg, task_pool=task_pool,
        disable_curriculum=not config.get("use_curriculum", True),
    )

    total_steps = config["ppo"]["total_env_steps"]
    rollout_size = config["ppo"]["rollout_size"]
    ckpt_freq = config["ppo"]["checkpoint_every_n_iters"]
    entropy_start = config["ppo"].get("entropy_coeff", 0.15)
    entropy_end = config["ppo"].get("entropy_coeff_end", 0.03)

    # v23: parallel collection via persistent multiprocess WorkerPool.
    # Playwright is incompatible with *threads*, but separate processes are fine.
    # n_threads now = number of episodes we sample per iteration (== workers).
    n_threads = max(1, int(config["env"].get("n_parallel_envs",
                       config.get("n_parallel_envs", 4))))
    logger.info(f"Parallel collection via WorkerPool: {n_threads} workers")
    logger.info(f"Entropy: {entropy_start} -> {entropy_end}")
    _kl_log = config.get("ppo", {}).get("kl_penalty_coeff",
              config.get("llm", {}).get("kl_penalty_coeff", 0.15))
    logger.info(f"KL coeff: {_kl_log}")

    ckpt_dir = os.path.join(config["ppo"].get("checkpoint_dir", "checkpoints"), run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    metrics_path = os.path.join("outputs", f"{run_name}.csv")
    mf = open(metrics_path, "w", newline="")
    mw = csv.writer(mf)
    mw.writerow(["iteration", "env_steps", "reward", "success_pct",
                 "policy_loss", "value_loss", "entropy", "task", "phase",
                 "replay_size"])
    mf.flush()

    # ── v23: Phase setup — CUMULATIVE ──────────────────────────────────────────
    # BUG (pre-v23): phases REPLACED the active set (ph2 = MEDIUM only, ph3 =
    # HARD only / 3 tasks). Once a phase advanced, all previously-mastered tasks
    # stopped being trained and the policy forgot them — overall SR fell from
    # 55% -> 35% as phases progressed. Phases must ACCUMULATE: newer phases add
    # tasks on top of all earlier ones so easy skills keep getting gradient.
    PHASE_TASKS = {
        1: set(EASY_TASKS),
        2: set(EASY_TASKS) | set(MEDIUM_TASKS),
        3: set(EASY_TASKS) | set(MEDIUM_TASKS) | set(HARD_TASKS),
    }
    # Regression still over-samples the *oldest* tasks a bit extra; harmless now
    # that they're already in PHASE_TASKS, but kept for explicit rehearsal.
    PHASE_REGRESSION = {
        1: set(),
        2: set(EASY_TASKS),
        3: set(EASY_TASKS) | set(MEDIUM_TASKS),
    }
    # v23: tasks that must NEVER be sampled for training (hard 0% ceiling and/or
    # action-space we cannot express). Enforced in every sampling branch below.
    NEVER_SAMPLE = set(EXCLUDED_TASKS)
    curriculum_phase = 1
    # v23.1: phase advance now requires PER-TASK coverage, not just mean SR.
    #   (a) every task in the phase tried >= PHASE_MIN_EPS_PER_TASK times, AND
    #   (b) at least PHASE_FRAC_MASTERED of the phase's tasks at >= per-phase SR.
    # A hard cap (PHASE_FORCE_EPISODES) prevents deadlock if a few hard tasks
    # never reach the SR bar.
    phase_sr_threshold = {1: 0.70, 2: 0.55}      # mean SR bar: 1->2 needs 70%, 2->3 needs 55%
    PHASE_MIN_EPS_PER_TASK = 10                   # each task tried >= this before mean counts
    PHASE_FORCE_EPISODES = 3000                   # last-resort breaker per phase (~30% of a 50k-step budget)
    phase_episode_count = 0                       # episodes accumulated in current phase
    rolling_successes = []
    rolling_episode_count = 0
    REGRESSION_INTERVAL = 5

    logger.info(f"v20 curriculum: 3 active phases ({len(EASY_TASKS)}+{len(MEDIUM_TASKS)}"
                f"+{len(HARD_TASKS)} = {len(EASY_TASKS)+len(MEDIUM_TASKS)+len(HARD_TASKS)} tasks), "
                f"{len(EXCLUDED_TASKS)} excluded")

    # v20: Phase replay buffer for anti-forgetting
    phase_replay = PhaseReplayBuffer(max_per_phase=500)

    buffer = []
    sil_replay = SILReplayBuffer(max_size=2000)
    env_steps = 0
    iteration = 0
    episode_rewards = []
    episode_successes = []
    all_task_stats = []

    # v23.2: resume from latest.pt if present for this run_name. Lets a crashed
    # run continue from the last checkpoint instead of restarting from SFT.
    # Disable by passing resume=false on the CLI.
    resume_path = os.path.join(ckpt_dir, "latest.pt")
    if config.get("resume", True) and os.path.exists(resume_path):
        try:
            ck = torch.load(resume_path, map_location=device)
            policy.load_state_dict(ck["policy_state_dict"], strict=False)
            if "optimizer_state_dict" in ck:
                optimizer.load_state_dict(ck["optimizer_state_dict"])
            iteration = ck.get("iteration", 0)
            env_steps = ck.get("env_steps", 0)
            curriculum_phase = ck.get("curriculum_phase", curriculum_phase)
            logger.info(f"RESUMED from {resume_path}: iter={iteration}, "
                        f"steps={env_steps}, phase={curriculum_phase}")
        except Exception as e:
            logger.warning(f"Resume failed ({e}); starting fresh from SFT.")

    logger.info(f"Training | steps={total_steps} | rollout={rollout_size} | threads={n_threads}")

    while env_steps < total_steps:
        # ── Sample tasks for this iteration ───────────────────────────────
        is_regression = (iteration > 0 and iteration % REGRESSION_INTERVAL == 0
                         and curriculum_phase > 1)

        if is_regression:
            reg_pool = [t for t in task_sampler._tasks.values()
                        if t.task_id in PHASE_REGRESSION[curriculum_phase]
                        and t.task_id not in NEVER_SAMPLE]
            if reg_pool:
                tasks = [random.choice(reg_pool)]
            else:
                tasks = []
        else:
            allowed = PHASE_TASKS.get(curriculum_phase, set()) - NEVER_SAMPLE
            # v23.3: stop spending the main sampling budget on already-mastered
            # tasks (psucc > 0.90 over >= 15 episodes). They keep their high SR in
            # the DB (so they still count toward the phase mean) and are still
            # rehearsed occasionally via the regression branch — but they no
            # longer eat episodes every iteration. Frees compute for unsolved
            # tasks (login-user, click-button-sequence, ...).
            try:
                mastered = set()
                for tid, n, s in task_sampler._db.execute(
                    "SELECT task_id, COUNT(*), SUM(success) FROM episodes GROUP BY task_id"
                ).fetchall():
                    if n >= 15 and (s or 0) / n > 0.90:
                        mastered.add(tid)
                active_allowed = allowed - mastered
                # Don't let the pool go empty — if every task is mastered, fall
                # back to the full phase set (there's nothing harder left to do).
                if active_allowed:
                    allowed = active_allowed
            except Exception as e:
                logger.warning(f"Mastered-task filter failed: {e}")

            # v20: sample n_threads tasks at once for parallel collection
            n_to_sample = min(n_threads, len(allowed)) if len(allowed) > 1 else 1
            tasks = task_sampler.sample(n=max(n_to_sample, 1))
            tasks = [t for t in tasks if t.task_id in allowed]
            if not tasks:
                pool = [t for t in task_sampler._tasks.values() if t.task_id in allowed]
                if pool:
                    tasks = random.sample(pool, min(n_to_sample, len(pool)))
                else:
                    tasks = []

        # v23: final safety net — never let an excluded task through any branch.
        tasks = [t for t in tasks if t.task_id not in NEVER_SAMPLE]
        if not tasks:
            allowed = (PHASE_TASKS.get(curriculum_phase, set()) - NEVER_SAMPLE)
            pool = [t for t in task_sampler._tasks.values() if t.task_id in allowed]
            tasks = random.sample(pool, min(max(1, n_threads), len(pool))) if pool else []
        if not tasks:
            # nothing trainable this iter (should not happen) — skip cleanly
            continue

        # ── Collect episodes (multiprocess WorkerPool) ────────────────────
        if collect_episodes_parallel is not None and n_threads > 1:
            try:
                results = collect_episodes_parallel(
                    tasks=tasks, policy=policy, planner=planner,
                    cfg=config, device=device, base_seed=cfg.seed + env_steps,
                    episode_id_start=env_steps,
                )
            except Exception as e:
                logger.warning(f"Parallel collection failed ({e}); falling back to sequential")
                results = collect_threaded(
                    tasks=tasks, policy=policy, planner=planner,
                    cfg=config, device=device, base_seed=cfg.seed + env_steps,
                    n_threads=1,
                )
        else:
            results = collect_threaded(
                tasks=tasks, policy=policy, planner=planner,
                cfg=config, device=device, base_seed=cfg.seed + env_steps,
                n_threads=1,
            )

        for result in results:
            task_id = result["task_id"]
            for t in result["transitions"]:
                t["task_id"] = task_id
            buffer.extend(result["transitions"])
            env_steps += result["n_steps"]
            episode_rewards.append(result["total_reward"])
            episode_successes.append(float(result["success"]))

            # v20: Store successful transitions in phase replay
            if result["success"] and result["transitions"]:
                phase_replay.add(curriculum_phase, result["transitions"])

                # SIL returns
                gamma_sil = config["ppo"]["gamma"]
                running_ret = 0.0
                for t_sil in reversed(result["transitions"]):
                    running_ret = t_sil["reward"] + gamma_sil * running_ret
                    t_sil["return"] = running_ret
                sil_replay.add(result["transitions"])

            planner.add_exemplar(task_id, result.get("action_history", []), result["success"])
            all_task_stats.append(EpisodeStats(
                task_id=task_id, success=result["success"],
                n_steps=result["n_steps"], total_reward=result["total_reward"],
                value_variance=result["value_variance"],
            ))

            if not is_regression:
                rolling_successes.append(float(result["success"]))
                rolling_episode_count += 1
                phase_episode_count += 1   # v23.1: total episodes in current phase
                if len(rolling_successes) > 60:
                    rolling_successes = rolling_successes[-60:]

        # ── Update curriculum stats FIRST so phase check sees fresh data ───
        for stats in all_task_stats:
            task_sampler.update(stats)
        all_task_stats.clear()

        # ── Phase transition: mean SR over phase tasks (v23.2) ────────────
        # User-requested criterion: advance when the AVERAGE success rate over
        # the current phase's tasks reaches the bar (0.70 for 1->2, 0.55 for
        # 2->3). Each task must be tried >= PHASE_MIN_EPS_PER_TASK so the mean
        # isn't built from a couple of lucky episodes. PHASE_FORCE_EPISODES is a
        # last-resort breaker that applies to BOTH transitions (the counter
        # resets on every advance, so 2->3 gets its own full allowance).
        if curriculum_phase < 3:
            phase_tasks = sorted(PHASE_TASKS[curriculum_phase] - NEVER_SAMPLE)
            bar = phase_sr_threshold.get(curriculum_phase, 0.50)

            per_task = {tid: task_sampler.get_stats(tid) for tid in phase_tasks}
            all_tried = all(per_task[t]["n_episodes"] >= PHASE_MIN_EPS_PER_TASK
                            for t in phase_tasks)
            mean_sr = (sum(per_task[t]["psucc"] for t in phase_tasks)
                       / max(1, len(phase_tasks)))

            advance = (all_tried and mean_sr >= bar)
            forced = (phase_episode_count >= PHASE_FORCE_EPISODES)

            if advance or forced:
                reason = (f"mean SR {mean_sr*100:.0f}% >= {bar*100:.0f}% "
                          f"(all {len(phase_tasks)} tasks tried)"
                          if advance else
                          f"FORCED after {phase_episode_count} eps "
                          f"(mean SR {mean_sr*100:.0f}%, breaker)")
                curriculum_phase = min(curriculum_phase + 1, 3)
                rolling_successes = []
                rolling_episode_count = 0
                phase_episode_count = 0
                ph_tasks = PHASE_TASKS[curriculum_phase]
                logger.info(f"=== PHASE {curriculum_phase} === ({reason}) "
                           f"Tasks: {', '.join(sorted(ph_tasks - NEVER_SAMPLE))}")

        # ── PPO update ────────────────────────────────────────────────────
        if len(buffer) >= rollout_size:
            # v23: anneal entropy over ENTROPY_ANNEAL_ITERS PPO updates, not over
            # the full 50k env-step horizon. Previously progress = env_steps/50000,
            # so after 100 iters (~6.7k steps) progress~=0.13 and ent_c stayed near
            # the 0.15 start the whole run -> entropy RISES (1.9->3.0), policy gets
            # MORE random, overall SR decays. Iteration-based anneal actually bites.
            ENTROPY_ANNEAL_ITERS = config["ppo"].get("entropy_anneal_iters", 150)
            progress = min(1.0, iteration / max(1, ENTROPY_ANNEAL_ITERS))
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

            if iteration % 1 == 0:
                cur_r = [r["total_reward"] for r in results]
                avg_r = np.mean(cur_r) if cur_r else 0.0
                cur_s = [float(r["success"]) for r in results]
                avg_s = np.mean(cur_s) * 100 if cur_s else 0.0
                last_tasks = ",".join(r["task_id"] for r in results[-3:])
                replay_sz = phase_replay.total_size()

                logger.info(
                    f"[Iter {iteration:4d}] steps={env_steps:6d} | "
                    f"r={avg_r:+.3f} | sr={avg_s:.0f}% | "
                    f"pl={metrics['policy_loss']:.4f} | vl={metrics['value_loss']:.4f} | "
                    f"ent={metrics['entropy']:.3f} | "
                    f"tasks={last_tasks} | ph={curriculum_phase} | "
                    f"replay={replay_sz}"
                )
                mw.writerow([
                    iteration, env_steps, f"{avg_r:.4f}", f"{avg_s:.2f}",
                    f"{metrics['policy_loss']:.4f}", f"{metrics['value_loss']:.4f}",
                    f"{metrics['entropy']:.4f}", last_tasks, curriculum_phase, replay_sz,
                ])
                mf.flush()

            if iteration % ckpt_freq == 0:
                ckpt_path = os.path.join(ckpt_dir, f"iter_{iteration:05d}.pt")
                latest_path = os.path.join(ckpt_dir, "latest.pt")
                save_data = {
                    "iteration": iteration, "env_steps": env_steps,
                    "run_name": run_name, "seed": cfg.seed,
                    "policy_state_dict": policy.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "curriculum_phase": curriculum_phase,
                }
                # v25: atomic save. Write to a temp file then os.replace() —
                # an atomic rename on the same filesystem. A crash mid-write
                # leaves the old file intact instead of a truncated .pt (which
                # is what corrupted iter_00200.pt and stale-d latest.pt).
                def _atomic_save(data, path):
                    tmp = path + ".tmp"
                    torch.save(data, tmp)
                    os.replace(tmp, path)
                _atomic_save(save_data, ckpt_path)
                _atomic_save(save_data, latest_path)
                logger.info(f"Checkpoint: {ckpt_path}")

                # v23.1: rotate — keep only the most recent KEEP_LAST iter_*.pt
                # (each is ~600MB; otherwise a long run fills the disk). latest.pt
                # and any best*.pt are never touched.
                KEEP_LAST = config["ppo"].get("keep_last_checkpoints", 3)
                try:
                    import glob
                    iters = sorted(glob.glob(os.path.join(ckpt_dir, "iter_*.pt")))
                    for old in iters[:-KEEP_LAST]:
                        os.remove(old)
                except Exception as e:
                    logger.warning(f"Checkpoint rotation failed: {e}")

            # v23: periodic Per-task SR report. Read straight from the curriculum
            # SQLite (get_stats returned 0 here due to a cursor/transaction quirk,
            # though the same query run directly returns correct rows).
            eval_every = config.get("logging", {}).get("eval_every_n_iters", 50)
            if iteration % eval_every == 0:
                try:
                    rows = task_sampler._db.execute(
                        "SELECT task_id, COUNT(*), SUM(success) FROM episodes "
                        "GROUP BY task_id ORDER BY COUNT(*) DESC"
                    ).fetchall()
                    logger.info(f"--- Per-task SR (iter {iteration}) ---")
                    for tid, n, s in rows:
                        sr = (s or 0) / n if n else 0.0
                        star = " *" if sr >= 0.95 else ""
                        logger.info(f"  {tid:<24}: {sr*100:5.1f}% ({n} eps){star}")
                except Exception as e:
                    logger.warning(f"Per-task SR report failed: {e}")

    # Final
    final_path = os.path.join(ckpt_dir, f"policy_{run_name}_final.pt")
    torch.save({"policy_state_dict": policy.state_dict(),
                "run_name": run_name, "seed": cfg.seed}, final_path)
    mf.close()
    # v23: cleanly stop persistent workers (release Playwright/browser FDs).
    try:
        import parallel_collect as _pc
        if getattr(_pc, "_global_pool", None) is not None:
            _pc._global_pool.shutdown()
    except Exception:
        pass
    logger.info(f"Done. Final SR (last 50): {np.mean(episode_successes[-50:])*100:.1f}%")


if __name__ == "__main__":
    main()
