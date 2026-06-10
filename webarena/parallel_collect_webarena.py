"""parallel_collect_webarena.py — Persistent WorkerPool for WebArena.

Architecture (same as MiniWob parallel_collect.py):
  Workers (CPU): run Chromium via BrowserGym, parse AXTree, execute actions
  Main (GPU):    policy.act(), planner.plan() — all GPU stays in main process

Adapted from parallel_collect.py:
  - browsergym.webarena instead of browsergym.miniwob
  - gym_id from task metadata (not hardcoded prefix)
  - WebArena reward shaping (task_info based)
  - fill_text extraction for WebArena forms
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import re
import signal
import time
import traceback
import uuid as _uuid
from typing import Any, Dict, List, Optional

import numpy as np
import torch

_TAG_TASK   = "task"
_TAG_OBS    = "obs"
_TAG_ACTION = "action"
_TAG_DONE   = "done"
_TAG_ERROR  = "error"
_TAG_STOP   = "stop"


# ═══════════════════════════════════════════════════════════════════════════════
# WORKER-SIDE (no torch, no GPU)
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_elements(obs, max_elements=64):
    INTERACTIVE = {
        "button","link","textbox","searchbox","combobox","checkbox","radio",
        "option","menuitem","tab","switch","spinbutton","slider","cell",
        "gridcell","treeitem","menuitemcheckbox","menuitemradio",
    }
    NAMED = {"generic","group","listitem","heading","img"}
    TEXT_ROLES = {"textbox","searchbox","input","combobox","textarea"}

    nodes = obs.get("axtree_object", {}).get("nodes", [])
    extra = obs.get("extra_element_properties", {})
    elems = []
    for node in nodes:
        bid = node.get("browsergym_id")
        if not bid:
            continue
        role_obj = node.get("role", {})
        role = role_obj.get("value","unknown") if isinstance(role_obj,dict) else str(role_obj)
        name_obj = node.get("name", {})
        name = name_obj.get("value","") if isinstance(name_obj,dict) else str(name_obj)
        props = {}
        for p in node.get("properties",[]):
            props[p.get("name","")] = p.get("value",{}).get("value","")
        el_extra = extra.get(bid, {})
        vis = el_extra.get("visibility", 0)
        click = el_extra.get("clickable", False)
        if not (role in INTERACTIVE or click or (role in NAMED and name.strip())
                or props.get("focusable") or "editable" in props):
            continue
        if vis < 0.1 and role not in INTERACTIVE:
            continue
        parts = [f"[{role}]"]
        if name: parts.append(f'"{name}"')
        parts.append(f"(bid={bid})")
        elems.append({
            "bid": bid, "role": role, "name": name,
            "text": " ".join(parts),
            "clickable": click,
            "bbox": el_extra.get("bbox") or [0,0,0,0],
        })
        if len(elems) >= max_elements:
            break
    return elems or [{"bid":"0","role":"generic","name":"","text":"[empty]",
                      "clickable":False,"bbox":[0,0,0,0]}]


def _extract_fill_text(task_desc, subgoal, element_name):
    for source in [subgoal, task_desc]:
        m = re.search(r'["\']([^"\']+)["\']', source)
        if m: return m.group(1)
    for source in [subgoal, task_desc]:
        m = re.search(r'(?:type|enter|search\s+for|fill)\s+(.+?)(?:\s+in\s+|$)',
                      source, re.IGNORECASE)
        if m:
            t = m.group(1).strip().strip("'\"")
            if t: return t
    el = element_name.lower()
    if "password" in el: return "admin1234"
    if "user" in el or "email" in el: return "admin"
    return "test"


def _to_action(atype, eidx, elems, task_desc, plan_fill, subgoal):
    TEXT_ROLES = {"textbox","searchbox","input","combobox","textarea"}
    eidx = min(eidx, len(elems)-1)
    el = elems[eidx]
    bid = el["bid"]
    role = el.get("role","")

    if atype == 0:  # click
        return f'click("{bid}")'
    elif atype == 1:  # type
        if role in TEXT_ROLES:
            ft = plan_fill or _extract_fill_text(task_desc, subgoal, el.get("name",""))
            ft = ft.replace('"', '\\"')
            return f'fill("{bid}", "{ft}")'
        return f'click("{bid}")'
    elif atype == 2:  # scroll
        return "scroll(0, 300)"
    elif atype == 3:  # select
        return f'click("{bid}")'
    elif atype == 4:  # goto — homepage сайта
        import os
        url = os.environ.get("SHOPPING", "http://webarena-cms")
        return f'goto("{url}")'
    elif atype == 5:  # go_back
        return "go_back()"
    elif atype == 6:  # stop/answer
        ans = (plan_fill or _extract_fill_text(task_desc, subgoal, "") or "done")
        ans = ans.replace('"', '\\"')[:200]
        return f'send_msg_to_user("{ans}")'
    return "noop()"


# ═══════════════════════════════════════════════════════════════════════════════
# WORKER LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def _worker_loop(wid, task_q, obs_q, act_q, res_q, env_cfg, rf_cfg):
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):
        pass

    import gymnasium as gym
    try:
        import browsergym.webarena  # noqa — register envs
    except ImportError:
        pass

    max_steps = env_cfg.get("max_steps_per_episode", 30)
    dom_k     = env_cfg.get("dom_candidates_k", 64)
    pmax      = env_cfg.get("policy_max_elems", 32)
    tms       = env_cfg.get("step_timeout_s", 30) * 1000
    headless  = env_cfg.get("headless", True)

    print(f"[Worker {wid}] ready (WebArena)", flush=True)

    while True:
        try:
            msg = task_q.get(timeout=60)
        except Exception:
            continue

        tag, payload = msg
        if tag == _TAG_STOP:
            print(f"[Worker {wid}] stopping", flush=True)
            break

        gym_id       = payload["gym_id"]
        task_name    = payload["task_name"]
        seed         = payload["seed"]
        episode_id   = payload["episode_id"]
        episode_uuid = payload["episode_uuid"]

        env = None
        try:
            env = gym.make(gym_id, headless=headless, timeout=tms)
            obs = None
            for attempt in range(3):
                try:
                    obs, info = env.reset(seed=seed)
                    break
                except Exception as e:
                    if attempt < 2:
                        time.sleep(2)
                        try: env.close()
                        except: pass
                        env = gym.make(gym_id, headless=headless, timeout=tms)
                    else:
                        raise e

            task_desc = obs.get("goal", info.get("goal", ""))
            hist, trans, vals = [], [], []
            total_r, success = 0.0, False
            subgoal = "Complete the task"
            plan_fill = ""

            for step in range(max_steps):
                elems = _extract_elements(obs, dom_k)[:pmax]
                dom_texts = [e["text"] for e in elems] or ["[empty page]"]

                obs_q.put((wid, episode_uuid, _TAG_OBS, {
                    "dom_texts":     dom_texts,
                    "task_desc":     task_desc,
                    "step":          step,
                    "achieved_wp":   [],
                    "action_history":hist[-5:],
                }))

                try:
                    action_msg = act_q.get(timeout=120)
                except Exception:
                    print(f"[Worker {wid}] action timeout step {step}", flush=True)
                    break

                if action_msg.get("episode_uuid") != episode_uuid:
                    continue

                atype    = action_msg["action_type"]
                eidx     = action_msg["element_idx"]
                lp       = action_msg["log_prob"]
                val      = action_msg["value"]
                subgoal  = action_msg.get("subgoal", subgoal)
                plan_fill= action_msg.get("fill_text", plan_fill)
                hidden_in= action_msg.get("hidden")
                vals.append(val)

                bg_action = _to_action(atype, eidx, elems, task_desc, plan_fill, subgoal)

                try:
                    nobs, bgr, term, trunc, sinfo = env.step(bg_action)
                except Exception:
                    break

                ti   = sinfo.get("task_info", {})
                done = term or trunc
                wa_success = bool(
                    ti.get("success", False)
                    or (ti.get("DONE_GLOBAL", False) and ti.get("REWARD_GLOBAL", 0) > 0)
                )
                if wa_success:
                    success = True
                    done = True
                # stop action — агент сам решил завершить
                if atype == 6:
                    done = True

                hist.append(bg_action[:80])

                # Reward shaping (WebArena)
                if done and wa_success:
                    sr = 1.0
                elif done:
                    sr = -0.1
                else:
                    sr = 0.01  # small step reward

                total_r += sr

                trans.append({
                    "dom_texts":   dom_texts,
                    "subgoal_text":subgoal,
                    "action_type": atype,
                    "element_idx": eidx,
                    "log_prob":    lp,
                    "value":       val,
                    "reward":      sr,
                    "done":        done,
                    "episode_id":  episode_id,
                    "task_id":     task_name,
                    "hidden":      hidden_in,
                })
                obs = nobs
                if done:
                    break

            res_q.put((wid, episode_uuid, _TAG_DONE, {
                "transitions":    trans,
                "total_reward":   total_r,
                "success":        success,
                "n_steps":        len(trans),
                "value_variance": float(np.var(vals)) if vals else 0.0,
                "task_id":        task_name,
                "site":           "unknown",
            }))

        except Exception as e:
            tb = traceback.format_exc()
            print(f"[Worker {wid}] error ({task_name}): {e}", flush=True)
            res_q.put((wid, episode_uuid, _TAG_ERROR, f"{task_name}: {e}\n{tb}"))
        finally:
            if env is not None:
                try: env.close()
                except: pass
                env = None


# ═══════════════════════════════════════════════════════════════════════════════
# WORKER POOL
# ═══════════════════════════════════════════════════════════════════════════════

class WorkerPool:
    def __init__(self, n_workers: int, env_cfg: dict, rf_cfg: dict):
        self.n = n_workers
        ctx = mp.get_context("spawn")
        self._task_q = ctx.Queue()
        self._obs_q  = ctx.Queue()
        self._res_q  = ctx.Queue()
        self._act_qs = [ctx.Queue() for _ in range(n_workers)]
        self._procs = []
        self._alive = True

        for wid in range(n_workers):
            p = ctx.Process(
                target=_worker_loop, daemon=True,
                args=(wid, self._task_q, self._obs_q,
                      self._act_qs[wid], self._res_q, env_cfg, rf_cfg),
            )
            p.start()
            self._procs.append(p)

    def collect(self, tasks, policy, planner, cfg, device,
                base_seed, episode_id_start=0, planner_call_freq=5,
                total_timeout=600.0, worker_timeout=120.0):
        if not self._alive:
            raise RuntimeError("WorkerPool shut down")

        n = len(tasks)
        llm_cfg = cfg.get("llm", {})
        planner_freq = llm_cfg.get("planner_call_freq", planner_call_freq)
        episode_uuids = [str(_uuid.uuid4())[:8] for _ in range(n)]

        uuid_to_wid = {}
        hidden_states = {}
        subgoals = {}
        fill_texts = {}

        for i, task in enumerate(tasks):
            gym_id = task.metadata.get("gym_id", f"browsergym/webarena.{task.task_id}")
            self._task_q.put((_TAG_TASK, {
                "gym_id":       gym_id,
                "task_name":    task.task_id,
                "seed":         base_seed + i,
                "episode_id":   episode_id_start + i,
                "episode_uuid": episode_uuids[i],
            }))

        active_uuids = set(episode_uuids)
        results = {}
        policy.eval()
        t0 = time.monotonic()
        worker_last_seen = {u: t0 for u in episode_uuids}

        while active_uuids:
            now = time.monotonic()
            if now - t0 > total_timeout:
                print(f"[Coordinator] Total timeout — dropping {len(active_uuids)}", flush=True)
                break

            for u in list(active_uuids):
                if now - worker_last_seen[u] > worker_timeout:
                    active_uuids.discard(u)

            while True:
                try:
                    wid, uuid, tag, data = self._res_q.get_nowait()
                except Exception:
                    break
                results[uuid] = data if tag == _TAG_DONE else None
                active_uuids.discard(uuid)

            if not active_uuids:
                break

            try:
                wid, uuid, tag, obs_data = self._obs_q.get(timeout=2.0)
            except Exception:
                continue

            if tag != _TAG_OBS or uuid not in active_uuids:
                continue

            uuid_to_wid[uuid] = wid
            worker_last_seen[uuid] = time.monotonic()

            dom_texts = obs_data["dom_texts"]
            step = obs_data["step"]

            if step % planner_freq == 0:
                try:
                    plan = planner.plan(
                        task_desc=obs_data["task_desc"],
                        dom_text="\n".join(dom_texts[:32]),
                        completed_waypoints=[],
                        action_history=obs_data.get("action_history", []),
                    )
                    subgoals[uuid] = plan.next_subgoal
                    fill_texts[uuid] = plan.skill_params.get("fill_text", "")
                except Exception:
                    pass

            sg = subgoals.get(uuid, "Complete the task")
            h_in = hidden_states.get(uuid)

            with torch.no_grad():
                act = policy.act(dom_texts, sg, hidden=h_in)

            new_h = act.get("new_hidden")
            if new_h is not None:
                hidden_states[uuid] = new_h.detach()
            pre_h = h_in.detach().cpu() if h_in is not None else None

            self._act_qs[wid].put({
                "episode_uuid": uuid,
                "action_type":  act["action_type"],
                "element_idx":  act["element_idx"],
                "log_prob":     act["log_prob"].item(),
                "value":        act["value"].item(),
                "subgoal":      sg,
                "fill_text":    fill_texts.get(uuid, ""),
                "hidden":       pre_h,
            })

        return [results[u] for u in episode_uuids if u in results and results[u] is not None]

    def shutdown(self, timeout=10.0):
        if not self._alive:
            return
        self._alive = False
        for _ in self._procs:
            self._task_q.put((_TAG_STOP, {}))
        deadline = time.monotonic() + timeout
        for p in self._procs:
            remaining = max(0.1, deadline - time.monotonic())
            p.join(timeout=remaining)
            if p.is_alive():
                p.kill()


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API (module-level pool, auto-created on first call)
# ═══════════════════════════════════════════════════════════════════════════════

_pool: Optional[WorkerPool] = None

def _get_pool(cfg):
    global _pool
    if _pool is None:
        env_cfg = cfg["env"]
        rf_cfg = cfg["reward"]
        n = max(1, int(env_cfg.get("n_parallel_envs", 4)))
        _pool = WorkerPool(n, env_cfg, rf_cfg)
        atexit.register(_pool.shutdown)
    return _pool


def collect_episodes_parallel(tasks, policy, planner, cfg, device,
                              base_seed, episode_id_start=0):
    n = len(tasks)
    if n <= 1:
        # Single task — use WebArenaAdapter directly (no pool overhead)
        from webagent_rl_plus.env.webarena_env import WebArenaAdapter
        from webagent_rl_plus.reward.reward_fusion import RewardFusion
        results = []
        for i, task in enumerate(tasks):
            adapter = WebArenaAdapter(
                task_id=task.task_id,
                headless=cfg["env"].get("headless", True),
                seed=base_seed + i,
                timeout_ms=cfg["env"].get("step_timeout_s", 30) * 1000,
            )
            rf = RewardFusion(cfg["reward"], disabled=not cfg.get("use_reward_fusion", True))
            try:
                r = adapter.run_episode(policy, planner, rf, cfg, device)
                r["task_id"] = task.task_id
                results.append(r)
            except Exception as e:
                print(f"Episode failed [{task.task_id}]: {e}", flush=True)
        return results

    pool = _get_pool(cfg)
    return pool.collect(tasks, policy, planner, cfg, device, base_seed,
                        episode_id_start=episode_id_start)
