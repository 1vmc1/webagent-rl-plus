"""webagent_rl_plus/env/webarena_env.py
Обёртка над BrowserGym WebArena для WebAgent-RL+.

Исправления относительно черновика:
  - extract_bg_elements: полная логика из train_miniwob (INTERACTIVE_ROLES и пр.)
  - policy_to_browsergym_action: извлечение fill_text из subgoal/task_desc
  - Корректный импорт констант из browser_env

Используется в webarena/train_webarena.py и webarena/eval_webarena.py.
"""

from __future__ import annotations

import os
import re
import time
from typing import Optional

import numpy as np

from webagent_rl_plus.utils.logging import get_logger
from webagent_rl_plus.env.browser_env import (
    ACTION_CLICK, ACTION_TYPE, ACTION_SCROLL, ACTION_SELECT,
    ACTION_GOTO, ACTION_GO_BACK, ACTION_STOP,
    INTERACTIVE_ROLES, INCLUDE_IF_NAMED, TEXT_INPUT_ROLES,
)

logger = get_logger(__name__)


# ── Константы сайтов ──────────────────────────────────────────────────────────

WEBARENA_SITES = {
    "shopping": {"env_var": "SHOPPING",  "default": "http://webarena-shopping"},
    "cms":      {"env_var": "CMS",       "default": "http://webarena-cms"},
    "gitlab":   {"env_var": "GITLAB",    "default": "http://webarena-gitlab"},
    "reddit":   {"env_var": "REDDIT",    "default": "http://webarena-reddit"},
    "map":      {"env_var": "MAP",       "default": "http://webarena-map:3000"},
}


def get_site_urls() -> dict[str, str]:
    urls = {}
    for site, info in WEBARENA_SITES.items():
        urls[site] = os.environ.get(info["env_var"], info["default"])
    return urls


def detect_site(task_id: str | int) -> str:
    try:
        import browsergym.webarena as wa
        task = wa.get_task(int(task_id))
        sites = task.sites if hasattr(task, "sites") else []
        if sites:
            return sites[0].lower()
    except Exception:
        pass
    return "unknown"


# ── Извлечение DOM-элементов ──────────────────────────────────────────────────

def extract_bg_elements(obs: dict, max_elements: int = 64) -> list[dict]:
    """
    Извлекает интерактивные DOM-элементы из BrowserGym observation.
    Полная логика из train_miniwob._extract_bg_elements.
    """
    # Текстовые роли — НЕ кликабельны, но несут контент (цены, названия, описания)
    TEXT_CONTENT_ROLES = {
        "StaticText", "text", "heading", "paragraph", "LabelText",
        "ListMarker", "code", "emphasis", "strong", "caption",
    }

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
        bbox = el_extra.get("bbox") or [0, 0, 0, 0]

        is_interactive = role in INTERACTIVE_ROLES
        is_named_generic = role in INCLUDE_IF_NAMED and name.strip()
        is_focusable = props.get("focusable", False)
        is_editable = "editable" in props
        # НОВОЕ: текстовый контент с непустым именем (цены, названия товаров)
        is_text_content = role in TEXT_CONTENT_ROLES and name.strip() and len(name.strip()) > 1

        if not (is_interactive or clickable or is_named_generic or is_focusable
                or is_editable or is_text_content):
            continue
        if visibility < 0.1 and not is_interactive and not is_text_content:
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
            "bid": bid, "role": role, "name": name,
            "text": " ".join(text_parts),
            "clickable": clickable, "bbox": bbox,
            "is_text": is_text_content,
        })
        if len(elements) >= max_elements:
            break

    return elements or [{
        "bid": "0", "role": "generic", "name": "",
        "text": "[empty]", "clickable": False, "bbox": [0, 0, 0, 0],
    }]


# ── Извлечение текста для fill ────────────────────────────────────────────────

def _extract_fill_text(task_desc: str, subgoal: str, element_name: str) -> str:
    """Извлекает текст для fill-действий из subgoal / task_desc / имени элемента."""
    for source in [subgoal, task_desc]:
        m = re.search(r'["\']([^"\']+)["\']', source)
        if m:
            return m.group(1)

    for source in [subgoal, task_desc]:
        m = re.search(
            r'(?:type|enter|search\s+for|fill\s+in|input)\s+(.+?)(?:\s+in\s+|\s+into\s+|$)',
            source, re.IGNORECASE,
        )
        if m:
            text = m.group(1).strip().strip("'\"")
            if text:
                return text

    el_lower = element_name.lower()
    if "password" in el_lower:
        return "admin1234"
    if "user" in el_lower or "email" in el_lower or "login" in el_lower:
        return "admin"

    return "test"


def policy_to_browsergym_action(
    act_out: dict,
    elements: list[dict],
    task_desc: str = "",
    subgoal: str = "",
) -> str:
    """Преобразует выход политики в BrowserGym action string (7 действий)."""
    action_type = act_out["action_type"]
    element_idx = min(act_out["element_idx"], len(elements) - 1)
    el = elements[element_idx]
    bid = el["bid"]
    role = el.get("role", "")

    if action_type == ACTION_CLICK:
        return f'click("{bid}")'
    elif action_type == ACTION_TYPE:
        if role in TEXT_INPUT_ROLES:
            fill_text = _extract_fill_text(task_desc, subgoal, el.get("name", ""))
            fill_text = fill_text.replace('"', '\\"')
            return f'fill("{bid}", "{fill_text}")'
        return f'click("{bid}")'
    elif action_type == ACTION_SCROLL:
        return "scroll(0, 300)"
    elif action_type == ACTION_SELECT:
        # select_option требует значение; берём fill_text или кликаем
        return f'click("{bid}")'
    elif action_type == ACTION_GOTO:
        # goto на homepage текущего сайта (для recovery / навигации)
        site_urls = get_site_urls()
        url = site_urls.get("shopping", "http://webarena-cms")
        return f'goto("{url}")'
    elif action_type == ACTION_GO_BACK:
        return "go_back()"
    elif action_type == ACTION_STOP:
        # stop/answer для info-seeking задач
        answer = _extract_fill_text(task_desc, subgoal, "") or "done"
        answer = answer.replace('"', '\\"')[:200]
        return f'send_msg_to_user("{answer}")'
    else:
        return "noop()"


# ── WebArena Adapter ──────────────────────────────────────────────────────────

class WebArenaAdapter:
    """Запуск одного эпизода WebArena через BrowserGym."""

    def __init__(self, task_id: str | int, headless: bool = True,
                 seed: int = 42, timeout_ms: int = 30000) -> None:
        self.task_id = str(task_id)
        self.gym_id = (
            f"browsergym/{self.task_id}"
            if self.task_id.startswith("webarena.")
            else f"browsergym/webarena.{self.task_id}"
        )
        self.headless = headless
        self.seed = seed
        self.timeout_ms = timeout_ms

    def run_episode(self, policy, planner, reward_fusion, cfg: dict, device) -> dict:
        import torch
        import gymnasium as gym

        max_steps    = cfg["env"].get("max_steps_per_episode", 30)
        dom_k        = cfg["env"].get("dom_candidates_k", 64)
        planner_freq = cfg.get("llm", {}).get("planner_call_freq", 5)

        env = gym.make(self.gym_id, headless=self.headless, timeout=self.timeout_ms)
        reward_fusion.reset()
        obs, info = env.reset(seed=self.seed)

        hidden          = policy.init_hidden(device)
        current_subgoal = "Complete the task"
        action_history: list[str]  = []
        transitions:    list[dict] = []
        total_reward    = 0.0
        values:         list[float] = []
        success         = False
        task_desc       = obs.get("goal", info.get("goal", "Complete the WebArena task"))

        for step in range(max_steps):
            bg_elements = extract_bg_elements(obs, max_elements=dom_k)
            dom_texts   = [el["text"] for el in bg_elements] or ["[empty page]"]
            dom_text_str = "\n".join(dom_texts[:32])

            # Планер каждые N шагов
            if step % planner_freq == 0:
                plan = planner.plan(
                    task_desc=task_desc, dom_text=dom_text_str,
                    completed_waypoints=[], action_history=action_history[-5:],
                )
                current_subgoal = plan.next_subgoal

            # Действие политики
            policy.eval()
            with torch.no_grad():
                act_out = policy.act(dom_texts, current_subgoal, hidden)

            hidden = act_out["new_hidden"]
            values.append(act_out["value"].item())

            bg_action = policy_to_browsergym_action(
                act_out, bg_elements,
                task_desc=task_desc, subgoal=current_subgoal,
            )

            # Шаг среды
            try:
                next_obs, bg_reward, terminated, truncated, step_info = env.step(bg_action)
            except Exception as e:
                logger.warning(f"WebArena step error [{self.task_id}]: {e}")
                break

            task_info = step_info.get("task_info", {})
            done = terminated or truncated

            wa_success = bool(
                task_info.get("success", False)
                or (task_info.get("DONE_GLOBAL", False)
                    and task_info.get("REWARD_GLOBAL", 0) > 0)
            )
            if wa_success:
                success = True
                done = True

            action_text = bg_action[:80]
            action_history.append(action_text)

            # ORM score
            orm_score = 0.0
            if done:
                if wa_success:
                    orm_score = 1.0
                elif bg_reward > 0:
                    orm_score = float(bg_reward)
                else:
                    orm_score = float(task_info.get("progress", 0.0))

            # Reward Fusion
            from webagent_rl_plus.env.verifier import VerifyResult

            step_r_dom = 0.01 if not done else 0.0
            if wa_success:
                step_r_dom = 1.0
            elif bg_reward > 0:
                step_r_dom = min(1.0, float(bg_reward))

            verify_result = VerifyResult(
                r_dom=step_r_dom, success=wa_success,
                passed=["task_success"] if wa_success else [],
                failed=[] if wa_success else ["task_success"],
            )

            reward_comp = reward_fusion.compute(
                verify_result=verify_result, orm_score=orm_score,
                action_text=action_text, action_history=action_history,
                waypoints_achieved=[],
                is_timeout=truncated and not terminated,
            )

            total_reward += reward_comp.total
            transitions.append({
                "dom_texts": dom_texts[:32], "subgoal_text": current_subgoal,
                "action_type": act_out["action_type"], "element_idx": act_out["element_idx"],
                "log_prob": act_out["log_prob"].item(), "value": act_out["value"].item(),
                "reward": reward_comp.total, "done": done,
            })

            obs = next_obs
            if done:
                break

        env.close()
        return {
            "transitions": transitions, "total_reward": total_reward,
            "success": success, "n_steps": len(transitions),
            "value_variance": float(np.var(values)) if values else 0.0,
            "task_id": self.task_id, "site": detect_site(self.task_id),
        }


# ── Пул задач ─────────────────────────────────────────────────────────────────

def build_webarena_task_pool(max_tasks: int = 647, allowed_sites: set[str] | None = None) -> list:
    from webagent_rl_plus.curriculum.task_sampler import TaskSpec
    tasks = []

    try:
        import browsergym.webarena as wa
        from browsergym.webarena.task import GenericWebArenaTask
        all_ids = wa.ALL_WEBARENA_TASK_IDS
    except (ImportError, AttributeError):
        logger.warning("browsergym.webarena недоступен, числовой пул")
        all_ids = list(range(812))

    skipped_unknown = 0
    skipped_site = 0
    skipped_error = 0

    for task_id in all_ids[:max_tasks]:
        tid = str(task_id)
        num = int(tid.split('.')[-1]) if '.' in tid else int(tid)
        desc, url, site = f"WebArena task {tid}", "", "unknown"

        try:
            t = GenericWebArenaTask(task_id=num, seed=42)
            cfg_t = t.task_configs[0] if t.task_configs else {}
            sites = cfg_t.get("sites", [])
            site = sites[0] if sites else "unknown"
            desc = cfg_t.get("intent", desc)
            url = cfg_t.get("start_url", "")
        except Exception:
            skipped_error += 1
            continue  # FIX: skip tasks where we can't determine the site

        # Skip tasks with unknown site
        if site == "unknown":
            skipped_unknown += 1
            continue

        # Filter by allowed sites
        if allowed_sites and site not in allowed_sites:
            skipped_site += 1
            continue

        # Skip tasks requiring OpenAI API (their eval uses LLM judge)
        eval_types = cfg_t.get("eval", {}).get("eval_types", [])
        require_llm = cfg_t.get("require_llm_judge", False)
        if require_llm or "llm" in str(eval_types).lower():
            continue

        gym_id = f"browsergym/{tid}" if tid.startswith("webarena.") else f"browsergym/webarena.{tid}"
        tasks.append(TaskSpec(
            task_id=tid, description=desc, start_url=url,
            predicates=[], waypoints=[],
            metadata={"gym_id": gym_id, "site": site},
        ))

    logger.info(
        f"WebArena task pool: {len(tasks)} tasks "
        f"(skipped: {skipped_error} errors, {skipped_unknown} unknown, {skipped_site} wrong site)"
    )
    return tasks


def get_eval_task_ids(start: int = 647) -> list[str]:
    try:
        import browsergym.webarena as wa
        all_ids = wa.ALL_WEBARENA_TASK_IDS
    except (ImportError, AttributeError):
        all_ids = list(range(812))
    return [str(tid) for tid in all_ids[start:]]
