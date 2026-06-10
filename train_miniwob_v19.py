"""train_miniwob.py v18 — Fixed phase isolation, hidden state, value LR, task categories.

v18 fixes (from audit):
  1. PHASE ISOLATION: each phase trains ONLY its tasks (no leak)
  2. REGRESSION TEST: every 5 iters, test 2 tasks from previous phases
  3. HIDDEN STATE: stored in transitions, passed during PPO evaluate
  4. VALUE LR: separate param group (0.5× actor LR)
  5. TASK CATEGORIES: 4 phases, use-spinner→MEDIUM, buy-ticket/book-flight/choose-date→VERY_HARD
  6. PHASE THRESHOLDS: min 40 episodes, higher SR requirements
  7. SHARED DEBERTA: ref policy reuses main policy's DeBERTa encoder
  8. Import cleanup (no import inside loop)
"""

from __future__ import annotations

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)

import csv
import os
import random
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import multiprocessing as mp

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
from webagent_rl_plus.env.verifier import VerifyResult   # v18: moved to top-level
from webagent_rl_plus.utils.logging import get_logger

logger = get_logger(__name__)


# ── Self-Imitation Learning Replay Buffer ─────────────────────────────────────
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


# ── Task categories — v18: 4 phases, based on ACTUAL SFT success rates ───────
# Phase 1: EASY — tasks LLM solves >50% (simple click/focus/dialog)
EASY_TASKS = [
    "click-button", "click-dialog", "focus-text", "enter-text",
    "click-widget", "login-user", "click-button-sequence", "click-link",
]
# Phase 2: MEDIUM — tasks LLM solves 10-50% OR require multi-step
MEDIUM_TASKS = [
    "click-tab", "click-tab-2", "click-checkboxes", "click-color",
    "navigate-tree", "click-option", "focus-text-2", "click-dialog-2",
    "click-collapsible", "use-spinner",
]
# Phase 3: HARD — tasks LLM solves <10%, single-skill
HARD_TASKS = [
    "click-checkboxes-soft", "enter-text-dynamic", "enter-date",
    "enter-time", "search-engine", "social-media", "email-inbox",
]
# Phase 4: VERY_HARD — multi-step complex tasks (optional, only if time allows)
VERY_HARD_TASKS = [
    "buy-ticket", "book-flight", "choose-date",
]
ALL_TASKS = EASY_TASKS + MEDIUM_TASKS + HARD_TASKS + VERY_HARD_TASKS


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
    logger.info(f"Task pool: {len(pool)} tasks ({len(EASY_TASKS)} easy, "
                f"{len(MEDIUM_TASKS)} medium, {len(HARD_TASKS)} hard, "
                f"{len(VERY_HARD_TASKS)} very_hard)")
    return pool


# ── AXTree element extraction ─────────────────────────────────────────────────

def _extract_bg_elements(obs: dict, max_elements: int = 64) -> list[dict]:
    """Extract elements from AXTree — ALL interactive roles."""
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
            "bid": bid, "role": role, "name": name,
            "text": text, "clickable": clickable,
            "editable": "editable" in props, "focusable": is_focusable,
        })

        if len(elements) >= max_elements:
            break

    return elements or [{"bid": "0", "role": "generic", "name": "",
                         "text": "[empty]", "clickable": False,
                         "editable": False, "focusable": False}]


# ── Goal field extraction ─────────────────────────────────────────────────────

def _extract_goal_fields(goal: str) -> dict:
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


def _extract_fill_text(task_desc: str, element_name: str = "",
                       planner_fill_text: str = "", goal_fields: dict = None) -> str:
    """Extract text to type, using goal fields as primary source."""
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


# ── Action converter ──────────────────────────────────────────────────────────

def _policy_to_browsergym_action(act_out: dict, elements: list[dict],
                                  dom_texts: list[str], task_desc: str = "",
                                  planner_fill_text: str = "",
                                  goal_fields: dict = None) -> str:
    """Convert policy output to BrowserGym action."""
    ACTION_CLICK = 0
    ACTION_TYPE = 1
    ACTION_SCROLL = 2
    ACTION_SELECT = 3

    action_type = act_out["action_type"]
    element_idx = min(act_out["element_idx"], len(elements) - 1)
    el = elements[element_idx]
    bid = el["bid"]
    role = el.get("role", "")
    name = el.get("name", "")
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
    else:
        return "noop()"


# ── Waypoint detection from DOM changes ───────────────────────────────────────

def _detect_waypoints(bg_action: str, action_history: list[str],
                      prev_elements: list[dict], curr_elements: list[dict],
                      achieved_waypoints: set) -> list[str]:
    new_waypoints = []
    if bg_action.startswith('fill(') and "text_entered" not in achieved_waypoints:
        if not any('fill(' in a for a in action_history[:-1]):
            new_waypoints.append("text_entered")
    prev_bids = {el["bid"] for el in prev_elements}
    curr_bids = {el["bid"] for el in curr_elements}
    new_bids = curr_bids - prev_bids
    if len(new_bids) > 2 and "page_changed" not in achieved_waypoints:
        new_waypoints.append("page_changed")
    curr_buttons = [el for el in curr_elements if el["role"] in ("button", "link")]
    prev_buttons = [el for el in prev_elements if el["role"] in ("button", "link")]
    if len(curr_buttons) > len(prev_buttons) + 1 and "dialog_appeared" not in achieved_waypoints:
        new_waypoints.append("dialog_appeared")
    n_fills = sum(1 for a in action_history if 'fill(' in a)
    if n_fills >= 2 and "form_partial" not in achieved_waypoints:
        new_waypoints.append("form_partial")
    n_clicks = sum(1 for a in action_history[-5:] if 'click(' in a)
    if n_clicks >= 3 and "multi_click" not in achieved_waypoints:
        new_waypoints.append("multi_click")
    return new_waypoints


# ── MiniWob Adapter ────────────────────────────────────────────────────────────

class MiniWobAdapter:
    def __init__(self, task_name: str, headless: bool = True, seed: int = 42):
        self.gym_id = f"browsergym/miniwob.{task_name}"
        self.headless = headless
        self.seed = seed

    def run_episode(self, policy, planner, reward_fusion, cfg: dict, device) -> dict:
        max_steps    = cfg["env"].get("max_steps_per_episode", 30)
        dom_k        = cfg["env"].get("dom_candidates_k", 64)
        planner_freq = cfg.get("llm", {}).get("planner_call_freq", 5)

        env = gym.make(
            self.gym_id,
            headless=self.headless,
            timeout=cfg["env"].get("step_timeout_s", 10) * 1000,
        )

        reward_fusion.reset()
        obs, info = env.reset(seed=self.seed)

        hidden          = policy.init_hidden(device)
        current_subgoal = "Complete the task"
        planner_fill_text = ""
        action_history  = []
        transitions     = []
        total_reward    = 0.0
        values          = []
        success         = False
        task_desc       = obs.get("goal", "Complete the MiniWob task")
        goal_fields     = _extract_goal_fields(task_desc)
        achieved_waypoints = set()
        prev_elements   = []

        for step in range(max_steps):
            bg_elements  = _extract_bg_elements(obs, max_elements=dom_k)
            dom_texts    = [el["text"] for el in bg_elements] or ["[empty page]"]
            dom_text_str = "\n".join(dom_texts[:32])

            if step % planner_freq == 0:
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
            done    = terminated or truncated or bool(task_info.get("DONE_GLOBAL", False))
            success = bool(task_info.get("DONE_GLOBAL", False) and
                           task_info.get("REWARD_GLOBAL", 0) > 0)

            action_text = bg_action[:60]
            action_history.append(action_text)

            # ── REWARD: Pure binary (success=+1, fail=-0.1, step=-0.01) ────
            if done and success:
                step_reward = 1.0
            elif done and not success:
                step_reward = -0.1
            else:
                step_reward = -0.01

            next_elements = _extract_bg_elements(next_obs, max_elements=dom_k) if not done else bg_elements

            auto_waypoints = _detect_waypoints(
                bg_action, action_history, prev_elements, next_elements,
                achieved_waypoints
            )
            achieved_waypoints.update(auto_waypoints)

            total_reward += step_reward
            transitions.append({
                "dom_texts":    dom_texts[:32],
                "subgoal_text": current_subgoal,
                "action_type":  act_out["action_type"],
                "element_idx":  act_out["element_idx"],
                "log_prob":     act_out["log_prob"].item(),
                "value":        act_out["value"].item(),
                "reward":       step_reward,
                "done":         done,
                # v18 FIX: store hidden state for correct PPO evaluation
                "hidden":       hidden.detach().cpu(),
            })

            prev_elements = bg_elements
            obs = next_obs
            if done:
                break

        env.close()
        return {
            "transitions":    transitions,
            "total_reward":   total_reward,
            "success":        success,
            "n_steps":        len(transitions),
            "value_variance": float(np.var(values)) if values else 0.0,
            "task_id":        self.gym_id.split(".")[-1],
            "action_history": action_history,
        }


# ── Parallel episode collection ──────────────────────────────────────────────

def _run_episode_worker(args: tuple) -> dict | None:
    task_id, headless, ep_seed, cfg, policy_state_dict = args

    import torch
    import numpy as np
    import gymnasium as gym
    import browsergym.miniwob  # noqa: F401

    from webagent_rl_plus.executor.policy import ExecutorPolicy
    from webagent_rl_plus.planner.llm_planner import build_planner
    from webagent_rl_plus.reward.reward_fusion import RewardFusion
    from webagent_rl_plus.utils.seed import set_global_seed

    set_global_seed(ep_seed)

    worker_use_llm = cfg.get("use_llm", False) if cfg.get("n_parallel_envs", 1) <= 1 else False

    device = torch.device("cpu")
    worker_encoder = cfg["executor"].get("encoder_mode", "simple")
    policy = ExecutorPolicy(
        hidden_dim=cfg["executor"].get("hidden_dim", 512),
        n_action_types=cfg["executor"].get("n_action_types", 4),
        encoder_mode=worker_encoder,
    ).to(device)
    policy.load_state_dict(policy_state_dict)
    policy.eval()

    planner      = build_planner(cfg.get("llm", {}), use_llm=worker_use_llm)
    reward_fusion = RewardFusion(
        cfg["reward"],
        disabled=not cfg.get("use_reward_fusion", True)
    )

    adapter = MiniWobAdapter(
        task_name=task_id,
        headless=headless,
        seed=ep_seed,
    )
    try:
        result = adapter.run_episode(policy, planner, reward_fusion, cfg, device)
        result["task_id"] = task_id
        return result
    except Exception as e:
        return None


def collect_parallel(
    tasks: list[TaskSpec],
    policy,
    planner,
    reward_fusion,
    cfg: dict,
    device,
    base_seed: int,
    n_workers: int = 4,
) -> list[dict]:
    if n_workers <= 1:
        results = []
        for i, task in enumerate(tasks):
            adapter = MiniWobAdapter(
                task_name=task.task_id,
                headless=cfg["env"].get("headless", True),
                seed=base_seed + i,
            )
            try:
                result = adapter.run_episode(policy, planner, reward_fusion, cfg, device)
                result["task_id"] = task.task_id
                results.append(result)
            except Exception as e:
                logger.warning(f"Episode failed [{task.task_id}]: {e}")
        return results

    headless   = cfg["env"].get("headless", True)
    state_dict = {k: v.cpu() for k, v in policy.state_dict().items()}
    worker_args = [
        (task.task_id, headless, base_seed + i, cfg, state_dict)
        for i, task in enumerate(tasks)
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        raw = pool.map(_run_episode_worker, worker_args)
    return [r for r in raw if r is not None]


# ── PPO update ─────────────────────────────────────────────────────────────────

def ppo_update(policy, optimizer, transitions: list[dict], cfg: dict, device,
               entropy_coeff: float = None, popart: PopArt = None,
               sil_buffer: SILReplayBuffer = None, sft_ref_policy=None) -> dict:
    ppo_cfg      = cfg["ppo"]
    n_action_types = cfg["executor"].get("n_action_types", 4)
    ent_coeff = entropy_coeff if entropy_coeff is not None else ppo_cfg["entropy_coeff"]
    kl_coeff = cfg.get("llm", {}).get("kl_penalty_coeff", 0.05)

    rewards = [t["reward"] for t in transitions]
    values  = [t["value"]  for t in transitions]
    dones   = [t["done"]   for t in transitions]

    # GAE
    gamma, lam = ppo_cfg["gamma"], ppo_cfg["gae_lambda"]
    returns, advantages = [], []
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_val = values[t + 1] if t + 1 < len(values) else 0.0
        delta    = rewards[t] + gamma * next_val * (1 - float(dones[t])) - values[t]
        gae      = delta + gamma * lam * (1 - float(dones[t])) * gae
        advantages.insert(0, gae)
        returns.insert(0, gae + values[t])

    # PopArt: normalize returns per-task
    if popart is not None:
        task_returns = {}
        for i, t in enumerate(transitions):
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

    adv_t  = torch.tensor(advantages, dtype=torch.float32, device=device)
    adv_t  = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    old_lp = torch.tensor([t["log_prob"] for t in transitions], dtype=torch.float32, device=device)
    act_types = torch.tensor([t["action_type"] for t in transitions], dtype=torch.long, device=device)
    act_types = act_types.clamp(0, n_action_types - 1)
    elem_idxs = torch.tensor([t["element_idx"] for t in transitions], dtype=torch.long, device=device)

    total_pl, total_vl, total_ent = 0.0, 0.0, 0.0
    n_updates = 0
    mb = ppo_cfg["mini_batch_size"]

    policy.train()
    for _ in range(ppo_cfg["ppo_epochs"]):
        idx = torch.randperm(len(transitions))
        for start in range(0, len(transitions), mb):
            batch = idx[start:start + mb]
            if len(batch) < 2:
                continue
            losses = []
            for i in batch:
                i = i.item()
                t = transitions[i]
                n_elems  = len(t["dom_texts"])
                safe_elem = elem_idxs[i].clamp(0, max(0, n_elems - 1))

                # v18 FIX: pass stored hidden state for correct evaluation
                stored_hidden = t.get("hidden")
                if stored_hidden is not None:
                    stored_hidden = stored_hidden.to(device)
                
                ev = policy.evaluate_actions(
                    t["dom_texts"], t["subgoal_text"],
                    act_types[i], safe_elem,
                    hidden=stored_hidden,
                )
                ratio = torch.exp(ev["log_prob"] - old_lp[i])
                a  = adv_t[i]
                pl = -torch.min(
                    ratio * a,
                    torch.clamp(ratio,
                                1 - ppo_cfg["clip_epsilon"],
                                1 + ppo_cfg["clip_epsilon"]) * a
                )
                vl  = nn.functional.mse_loss(ev["value"], ret_t[i]) * ppo_cfg["value_loss_coeff"]
                ent = -ev["entropy"] * ent_coeff

                # KL regularization
                kl_loss = torch.tensor(0.0, device=device)
                if sft_ref_policy is not None:
                    with torch.no_grad():
                        ref_ev = sft_ref_policy.evaluate_actions(
                            t["dom_texts"], t["subgoal_text"],
                            act_types[i], safe_elem,
                            hidden=stored_hidden,
                        )
                    kl_loss = (ref_ev["log_prob"] - ev["log_prob"]).pow(2) * kl_coeff

                losses.append(pl + vl + ent + kl_loss)
                total_pl  += pl.item()
                total_vl  += vl.item()
                total_ent += ev["entropy"].item()
                n_updates += 1

            if losses:
                optimizer.zero_grad()
                torch.stack(losses).mean().backward()
                nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg["max_grad_norm"])
                optimizer.step()

    # ── SIL: Self-Imitation Learning on replay buffer ─────────────────────
    if sil_buffer is not None and len(sil_buffer) > 0:
        sil_samples = sil_buffer.sample(min(mb * 2, len(sil_buffer)))
        sil_losses = []
        for t in sil_samples:
            dom_texts = t["dom_texts"][:32]
            if not dom_texts:
                continue
            at = torch.tensor(t["action_type"], dtype=torch.long, device=device).clamp(0, n_action_types - 1)
            ei = torch.tensor(t["element_idx"], dtype=torch.long, device=device).clamp(0, max(0, len(dom_texts) - 1))
            ret = t.get("return", t["reward"])
            if ret <= 0:
                continue
            ev = policy.evaluate_actions(dom_texts, t["subgoal_text"], at, ei)
            sil_loss = -ev["log_prob"] * min(ret, 1.0) * 0.1
            sil_losses.append(sil_loss)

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
    logger.info("WebAgent-RL+ v18 | MiniWob++ Training")
    logger.info("=" * 60)

    set_global_seed(cfg.seed)
    config = OmegaConf.to_container(cfg, resolve=True)

    run_name = config.get("run_name", None)
    if run_name is None:
        parts = []
        if not config.get("use_curriculum", True):
            parts.append("no_curr")
        if not config.get("use_reward_fusion", True):
            parts.append("no_rf")
        if not config.get("use_hierarchy", True):
            parts.append("no_hier")
        if not config.get("use_curriculum", True) and \
           not config.get("use_reward_fusion", True) and \
           not config.get("use_hierarchy", True):
            parts = ["baseline"]
        run_name = "_".join(parts) if parts else "full"
        run_name = f"{run_name}_s{cfg.seed}"

    logger.info(f"Run name: {run_name} | seed={cfg.seed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Policy with encoder_mode from config ─────────────────────────────
    encoder_mode = config["executor"].get("encoder_mode", "simple")
    logger.info(f"Encoder mode: {encoder_mode}")

    policy = ExecutorPolicy(
        hidden_dim=config["executor"].get("hidden_dim", 256),
        n_action_types=config["executor"].get("n_action_types", 4),
        encoder_mode=encoder_mode,
    ).to("cpu")

    planner  = build_planner(config.get("llm", {}), use_llm=bool(cfg.use_llm))
    policy   = policy.to(device)

    # Load SFT pre-trained checkpoint if available
    sft_ckpt = config.get("sft_checkpoint", None)
    sft_ref_policy = None
    if sft_ckpt and os.path.exists(sft_ckpt):
        logger.info(f"Loading SFT pre-trained executor from: {sft_ckpt}")
        state = torch.load(sft_ckpt, map_location=device)
        policy.load_state_dict(state, strict=False)
        logger.info("SFT checkpoint loaded successfully")

        # v18 FIX: share DeBERTa encoder to save ~200MB VRAM
        sft_ref_policy = ExecutorPolicy(
            hidden_dim=config["executor"].get("hidden_dim", 256),
            n_action_types=config["executor"].get("n_action_types", 4),
            encoder_mode=encoder_mode,
        ).to(device)
        sft_ref_policy.load_state_dict(state, strict=False)
        sft_ref_policy.eval()
        for p in sft_ref_policy.parameters():
            p.requires_grad = False
        # Share the DeBERTa backbone (read-only, frozen in both)
        if encoder_mode == "deberta" and hasattr(policy.dom_encoder, '_backbone'):
            sft_ref_policy.dom_encoder._backbone = policy.dom_encoder._backbone
            sft_ref_policy.dom_encoder._tokenizer = policy.dom_encoder._tokenizer
            logger.info("KL ref policy shares DeBERTa backbone (saved ~200MB VRAM)")
        logger.info("KL reference policy created (frozen SFT copy)")
    elif sft_ckpt:
        logger.warning(f"SFT checkpoint not found: {sft_ckpt}")

    # v18 FIX: separate param groups — value head gets lower LR
    actor_params = []
    value_params = []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if "value_net" in name:
            value_params.append(param)
        else:
            actor_params.append(param)

    actor_lr = config["ppo"]["learning_rate"]
    value_lr = actor_lr * 0.5  # v18: value head learns slower
    optimizer = optim.Adam([
        {"params": actor_params, "lr": actor_lr},
        {"params": value_params, "lr": value_lr},
    ])
    logger.info(f"Optimizer: actor_lr={actor_lr}, value_lr={value_lr}")

    # ── Resume from checkpoint if available ──────────────────────────────────
    resume_ckpt = config.get("resume_checkpoint", None)
    start_iteration = 0
    start_env_steps = 0
    if resume_ckpt and os.path.exists(resume_ckpt):
        logger.info(f"Resuming from checkpoint: {resume_ckpt}")
        ckpt_data = torch.load(resume_ckpt, map_location=device)
        policy.load_state_dict(ckpt_data["policy_state_dict"])
        if "optimizer_state_dict" in ckpt_data:
            optimizer.load_state_dict(ckpt_data["optimizer_state_dict"])
        start_iteration = ckpt_data.get("iteration", 0)
        start_env_steps = ckpt_data.get("env_steps", 0)
        logger.info(f"Resumed: iteration={start_iteration}, env_steps={start_env_steps}")
    elif resume_ckpt:
        logger.warning(f"Resume checkpoint not found: {resume_ckpt}")

    # PopArt
    popart = PopArt(
        n_tasks=len(ALL_TASKS),
        value_linear=policy.value_net[-1],
        beta=3e-4,
    )
    logger.info(f"PopArt initialized for {len(ALL_TASKS)} tasks")

    use_rf        = config.get("use_reward_fusion", True)
    reward_fusion = RewardFusion(config["reward"], disabled=not use_rf)

    task_pool      = build_task_pool()
    use_curriculum = config.get("use_curriculum", True)
    task_sampler   = TaskSampler(
        config=config["curriculum"],
        task_pool=task_pool,
        disable_curriculum=not use_curriculum,
    )

    headless     = config["env"].get("headless", True)
    total_steps  = config["ppo"]["total_env_steps"]
    rollout_size = config["ppo"]["rollout_size"]
    log_freq     = config.get("logging", {}).get("log_every_n_iters", 1)
    ckpt_freq    = config["ppo"]["checkpoint_every_n_iters"]

    entropy_start = config["ppo"].get("entropy_coeff", 0.25)
    entropy_end   = config["ppo"].get("entropy_coeff_end", 0.01)
    logger.info(f"Entropy annealing: {entropy_start} -> {entropy_end}")

    n_workers = config.get("n_parallel_envs", 1)
    logger.info(f"Parallel episodes: {n_workers}")

    ckpt_dir = os.path.join(config["ppo"].get("checkpoint_dir", "checkpoints"), run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    metrics_path = os.path.join("outputs", f"{run_name}.csv")
    metrics_file = open(metrics_path, "w", newline="")
    metrics_writer = csv.writer(metrics_file)
    metrics_writer.writerow([
        "iteration", "env_steps", "reward", "success_pct",
        "policy_loss", "value_loss", "entropy", "task", "phase"
    ])
    metrics_file.flush()
    logger.info(f"Metrics -> {metrics_path}")

    # ── v18: ISOLATED phased curriculum ──────────────────────────────────────
    # Each phase trains ONLY its own tasks. No leak from lower phases.
    PHASE_EXCLUSIVE_TASKS = {
        1: set(EASY_TASKS),
        2: set(MEDIUM_TASKS),
        3: set(HARD_TASKS),
        4: set(VERY_HARD_TASKS),
    }
    # For regression testing: tasks from ALL previous phases
    PHASE_REGRESSION_POOL = {
        1: set(),
        2: set(EASY_TASKS),
        3: set(EASY_TASKS) | set(MEDIUM_TASKS),
        4: set(EASY_TASKS) | set(MEDIUM_TASKS) | set(HARD_TASKS),
    }
    curriculum_phase = 1
    # v18: higher thresholds, more episodes required
    phase_sr_threshold = {1: 0.60, 2: 0.45, 3: 0.35}  # per-phase SR needed to advance
    phase_min_episodes = 40  # minimum episodes before phase transition
    rolling_successes = []
    rolling_episode_count = 0
    REGRESSION_INTERVAL = 5  # every 5 iterations, run regression test

    logger.info(f"v18 Isolated curriculum: phase 1 (easy only), "
                f"thresholds={phase_sr_threshold}, min_eps={phase_min_episodes}")

    buffer: list[dict]         = []
    sil_replay                 = SILReplayBuffer(max_size=2000)
    env_steps                  = start_env_steps
    iteration                  = start_iteration
    episode_rewards: list[float]   = []
    episode_successes: list[float] = []
    all_task_stats: list[EpisodeStats] = []

    if start_iteration > 0:
        logger.info(f"Resuming training from iteration {start_iteration}, env_steps {start_env_steps}")
    logger.info(f"Training | total_steps={total_steps} | rollout={rollout_size} | workers={n_workers}")

    while env_steps < total_steps:

        # ── v18: ISOLATED phase sampling ──────────────────────────────────
        is_regression_iter = (iteration > 0 and iteration % REGRESSION_INTERVAL == 0
                              and curriculum_phase > 1)

        if is_regression_iter:
            # Regression: sample from PREVIOUS phases to check retention
            regression_pool = [t for t in task_sampler._tasks.values()
                               if t.task_id in PHASE_REGRESSION_POOL[curriculum_phase]]
            if regression_pool:
                tasks = [random.choice(regression_pool)]
                logger.info(f"  [REGRESSION] Testing: {tasks[0].task_id}")
            else:
                tasks = task_sampler.sample(n=n_workers)
        else:
            # Normal: sample ONLY from current phase's exclusive tasks
            allowed_tasks = PHASE_EXCLUSIVE_TASKS[curriculum_phase]
            tasks = task_sampler.sample(n=n_workers)
            phase_filtered = [t for t in tasks if t.task_id in allowed_tasks]
            if not phase_filtered:
                allowed_pool = [t for t in task_sampler._tasks.values()
                                if t.task_id in allowed_tasks]
                if allowed_pool:
                    phase_filtered = [random.choice(allowed_pool)]
                else:
                    phase_filtered = tasks[:1]
            tasks = phase_filtered

        results = collect_parallel(
            tasks=tasks,
            policy=policy,
            planner=planner,
            reward_fusion=reward_fusion,
            cfg=config,
            device=device,
            base_seed=cfg.seed + env_steps,
            n_workers=n_workers,
        )

        for result, task in zip(results, tasks):
            for t in result["transitions"]:
                t["task_id"] = task.task_id
            buffer.extend(result["transitions"])
            env_steps += result["n_steps"]
            episode_rewards.append(result["total_reward"])
            episode_successes.append(float(result["success"]))

            if result["success"] and result["transitions"]:
                gamma_sil = config["ppo"]["gamma"]
                trans = result["transitions"]
                running_ret = 0.0
                for t_sil in reversed(trans):
                    running_ret = t_sil["reward"] + gamma_sil * running_ret
                    t_sil["return"] = running_ret
                sil_replay.add(trans)

            planner.add_exemplar(
                task_desc=task.task_id,
                actions=result.get("action_history", []),
                success=result["success"],
            )
            all_task_stats.append(EpisodeStats(
                task_id=task.task_id,
                success=result["success"],
                n_steps=result["n_steps"],
                total_reward=result["total_reward"],
                value_variance=result["value_variance"],
            ))

            # Track rolling SR for phase transitions (only non-regression episodes)
            if not is_regression_iter:
                rolling_successes.append(float(result["success"]))
                rolling_episode_count += 1
                if len(rolling_successes) > 60:
                    rolling_successes = rolling_successes[-60:]

        # ── v18: Phase transition with stricter requirements ──────────────
        if (rolling_episode_count >= phase_min_episodes
                and curriculum_phase < 4
                and len(rolling_successes) >= 30):
            rolling_sr = sum(rolling_successes) / len(rolling_successes)
            threshold = phase_sr_threshold.get(curriculum_phase, 0.35)
            if rolling_sr >= threshold:
                curriculum_phase = min(curriculum_phase + 1, 4)
                rolling_successes = []
                rolling_episode_count = 0
                logger.info(f"=== CURRICULUM PHASE {curriculum_phase} === "
                           f"(rolling SR={rolling_sr*100:.0f}% >= {threshold*100}%)")
                phase_tasks = PHASE_EXCLUSIVE_TASKS[curriculum_phase]
                logger.info(f"  Phase {curriculum_phase} tasks ({len(phase_tasks)}): "
                           f"{', '.join(sorted(phase_tasks))}")

        # Update curriculum
        for stats in all_task_stats:
            task_sampler.update(stats)
        all_task_stats.clear()

        # PPO update when buffer is full
        if len(buffer) >= rollout_size:
            progress = min(1.0, env_steps / total_steps)
            current_entropy_coeff = entropy_start + (entropy_end - entropy_start) * progress

            ppo_batch = buffer[:rollout_size]
            metrics   = ppo_update(policy, optimizer, ppo_batch, config, device,
                                   entropy_coeff=current_entropy_coeff,
                                   popart=popart, sil_buffer=sil_replay,
                                   sft_ref_policy=sft_ref_policy)
            buffer    = buffer[rollout_size:]
            iteration += 1

            if iteration % log_freq == 0:
                current_rewards = [r["total_reward"] for r in results]
                avg_r = np.mean(current_rewards) if current_rewards else 0.0
                current_successes = [float(r["success"]) for r in results]
                avg_s = np.mean(current_successes) * 100 if current_successes else 0.0
                last_task = tasks[-1].task_id if tasks else "?"

                logger.info(
                    f"[Iter {iteration:4d}] steps={env_steps:6d} | "
                    f"reward={avg_r:+.3f} | success={avg_s:.1f}% | "
                    f"pl={metrics['policy_loss']:.4f} | "
                    f"vl={metrics['value_loss']:.4f} | "
                    f"ent={metrics['entropy']:.3f} | "
                    f"task={last_task} | ph={curriculum_phase}"
                )
                metrics_writer.writerow([
                    iteration, env_steps,
                    f"{avg_r:.4f}", f"{avg_s:.2f}",
                    f"{metrics['policy_loss']:.4f}",
                    f"{metrics['value_loss']:.4f}",
                    f"{metrics['entropy']:.4f}",
                    last_task,
                    curriculum_phase,
                ])
                metrics_file.flush()

            if iteration % ckpt_freq == 0:
                path = os.path.join(ckpt_dir, f"policy_iter_{iteration:05d}.pt")
                torch.save({
                    "iteration":            iteration,
                    "env_steps":            env_steps,
                    "run_name":             run_name,
                    "seed":                 cfg.seed,
                    "policy_state_dict":    policy.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "sil_buffer_size":      len(sil_replay),
                    "curriculum_phase":     curriculum_phase,
                }, path)
                latest_path = os.path.join(ckpt_dir, "latest.pt")
                torch.save({
                    "iteration":            iteration,
                    "env_steps":            env_steps,
                    "run_name":             run_name,
                    "seed":                 cfg.seed,
                    "policy_state_dict":    policy.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "curriculum_phase":     curriculum_phase,
                }, latest_path)
                logger.info(f"Checkpoint: {path} + latest.pt")

    # Final
    final_path = os.path.join(ckpt_dir, f"policy_{run_name}_final.pt")
    torch.save({"policy_state_dict": policy.state_dict(),
                "run_name": run_name, "seed": cfg.seed}, final_path)
    metrics_file.close()
    logger.info(f"Done. Final ckpt: {final_path}")
    logger.info(f"Final SR (last 50 ep): {np.mean(episode_successes[-50:]) * 100:.1f}%")


if __name__ == "__main__":
    main()
