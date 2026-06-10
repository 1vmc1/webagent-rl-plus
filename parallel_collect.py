"""parallel_collect.py — Persistent workers + centralized GPU inference.

ARCHITECTURE (FD-leak fix):
  OLD: spawn 4 processes per iteration → 880 dead procs after 220 iters → FD exhaustion
  NEW: spawn N workers ONCE at startup, reuse them across all iterations via task queues

Workers (CPU): run Chromium, parse AXTree, compute rewards
Main (GPU): policy.act(), planner.plan()

Public API (same as before — train_miniwob.py needs zero changes):
    pool = WorkerPool(n_workers, env_cfg, rf_cfg)   # call once at startup
    results = pool.collect(tasks, policy, planner, cfg, device, seed)
    pool.shutdown()                                  # call at end / signal handler

Backward-compat wrapper (no changes to call sites):
    collect_episodes_parallel(tasks, policy, planner, cfg, device, seed, ...)
    → creates a module-level pool on first call, reuses it forever
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import re
import signal
import time
import traceback
from typing import Any, Dict, List, Optional

import numpy as np
import torch

# ── Message tags ─────────────────────────────────────────────────────────────
_TAG_TASK   = "task"    # main → worker: new task to run
_TAG_OBS    = "obs"     # worker → main: observation, wants action
_TAG_ACTION = "action"  # main → worker: action response
_TAG_DONE   = "done"    # worker → main: episode finished
_TAG_ERROR  = "error"   # worker → main: unrecoverable error
_TAG_STOP   = "stop"    # main → worker: graceful shutdown


# ═══════════════════════════════════════════════════════════════════════════════
# WORKER-SIDE HELPERS  (pure Python, no torch, no GPU models)
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_elements(obs, max_elements=64):
    INTERACTIVE = {
        "button","link","textbox","searchbox","combobox","checkbox","radio",
        "option","menuitem","tab","switch","spinbutton","slider","cell",
        "gridcell","treeitem","menuitemcheckbox","menuitemradio",
    }
    NAMED = {"generic","group","listitem","heading","img"}
    nodes = obs.get("axtree_object", {}).get("nodes", [])
    extra = obs.get("extra_element_properties", {})
    elems = []
    # v25 (#B): grab datepicker month header (StaticText, no bid) for navigation
    _MONTHS = {"january","february","march","april","may","june","july",
               "august","september","october","november","december"}
    cal_month = ""
    for node in nodes:
        nm_obj = node.get("name", {})
        nm = nm_obj.get("value","") if isinstance(nm_obj,dict) else str(nm_obj)
        if nm.strip().lower() in _MONTHS:
            cal_month = nm.strip()
            break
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
        inter = role in INTERACTIVE
        named = role in NAMED and name.strip()
        focus = props.get("focusable", False)
        edit = "editable" in props
        if not (inter or click or named or focus or edit):
            continue
        if vis < 0.1 and not inter:
            continue
        parts = [f"[{role}]"]
        if name: parts.append(f'"{name}"')
        parts.append(f"(bid={bid})")
        if props.get("editable"): parts.append("[editable]")
        if props.get("checked") is True: parts.append("[checked]")
        elems.append({"bid":bid,"role":role,"name":name,"text":" ".join(parts),
                       "clickable":click,"editable":edit,"focusable":focus,
                       "_cal_month":cal_month})
        if len(elems) >= max_elements:
            break
    return elems or [{"bid":"0","role":"generic","name":"","text":"[empty]",
                       "clickable":False,"editable":False,"focusable":False,"_cal_month":""}]


def _goal_fields(goal):
    fields = {}
    for k,v in re.findall(r"(\w+)\s*[:\s]*['\"]([^'\"]+)['\"]", goal):
        fields[k.lower()] = v
    if not fields:
        for i,q in enumerate(re.findall(r"['\"]([^'\"]+)['\"]", goal)):
            fields[f"text_{i}"] = q
    for i,d in enumerate(re.findall(r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})", goal)):
        fields[f"date_{i}"] = d
    for i,t in enumerate(re.findall(r"(\d{1,2}:\d{2}(?:\s*[AP]M)?)", goal, re.I)):
        fields[f"time_{i}"] = t
    slots = []
    m_date = re.search(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})", goal)
    m_time = re.search(r"(\d{1,2}):(\d{2})\s*([AP]M)?", goal, re.I)
    m_spin = re.search(r"\bselect\s+(-?\d+)\b", goal, re.I)
    quoted = re.findall(r"['\"]([^'\"]+)['\"]", goal)
    if m_date:
        slots = [m_date.group(1), m_date.group(2), m_date.group(3)]
    elif m_time:
        slots = [m_time.group(1), m_time.group(2)]
        if m_time.group(3): slots.append(m_time.group(3).upper())
    elif m_spin:
        slots = [m_spin.group(1)]
    elif quoted:
        slots = quoted[:]
    fields["_slots"] = slots
    return fields


def _fill_text(task_desc, el_name="", plan_fill="", gf=None, elems=None, eidx=None):
    el = el_name.lower()
    # v25: positional slot fill — highest priority. Matches this editable
    # field's position among ALL editable fields (spinbutton included) to the
    # ordered _slots list. Mirrors train_miniwob._extract_fill_text exactly.
    if gf and elems is not None and eidx is not None:
        slots = gf.get("_slots") or []
        if slots:
            EDITABLE = {"textbox","searchbox","combobox","spinbutton","input"}
            ed_bids = [e["bid"] for e in elems
                       if e.get("role","") in EDITABLE or e.get("editable")]
            cur = elems[min(eidx, len(elems)-1)]
            cur_bid = cur["bid"]
            cur_name = (cur.get("name") or "").strip().lower()
            NAME_SLOT = {"month":0,"day":1,"year":2,"hours":0,"minutes":1,"am/pm":2}
            if cur_name in NAME_SLOT and NAME_SLOT[cur_name] < len(slots):
                return slots[NAME_SLOT[cur_name]]
            if cur_bid in ed_bids:
                pos = ed_bids.index(cur_bid)
                if pos < len(slots):
                    return slots[pos]
    if gf:
        if "password" in el or "pass" in el:
            for k in ("password", "pass"):
                if k in gf: return gf[k]
        if any(x in el for x in ("user", "login", "email")):
            for k in ("username", "user", "login", "email"):
                if k in gf: return gf[k]
        if el.strip():
            for k, v in gf.items():
                if k == "_slots": continue
                if k in el or el in k: return v
        if "date" in el:
            for k, v in gf.items():
                if "date" in k: return v
        if "time" in el:
            for k, v in gf.items():
                if "time" in k: return v

    if plan_fill and plan_fill not in ("","test","null","None"):
        return plan_fill
    if gf:
        for k in sorted(gf):
            if k.startswith("text_"): return gf[k]
        if gf: return list(gf.values())[0]

    td = task_desc.lower()
    if "password" in el:
        m = re.search(r"password\s*[:\s]*['\"]([^'\"]+)['\"]", td)
        if m: return m.group(1)
    if any(x in el for x in ("user","login","email")):
        m = re.search(r"(?:username|user|login|email)\s*[:\s]*['\"]([^'\"]+)['\"]", td)
        if m: return m.group(1)
    if "date" in el or "date" in td:
        m = re.search(r'(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})', task_desc)
        if m: return m.group(1)
    if "time" in el or "time" in td:
        m = re.search(r'(\d{1,2}:\d{2})', task_desc)
        if m: return m.group(1)
    matches = re.findall(r"['\"]([^'\"]+)['\"]", task_desc)
    if matches: return matches[0]
    w = task_desc.strip().split()
    return w[-1] if w else "test"


def _datepicker_action(elems, gf, eidx):
    """v25 (#B): mirror of train_miniwob._datepicker_action. Scripted month
    navigation + slot-guided day click for choose-date."""
    if not gf:
        return None
    slots = gf.get("_slots") or []
    if len(slots) < 2:
        return None
    names = {}
    for e in elems:
        key = (e.get("name") or "").strip().lower()
        if key and key not in names:
            names[key] = e
    has_spinbutton = any(e.get("role", "") == "spinbutton" for e in elems)
    cal_open = ("prev" in names or "next" in names)
    if not cal_open:
        if has_spinbutton or len(slots) < 3:
            return None
        date_tb = None
        for e in elems:
            if e.get("role", "") in ("textbox", "input") or e.get("editable"):
                date_tb = e
                break
        if date_tb is not None:
            return f'click("{date_tb["bid"]}")'
        return None
    MONTHS = ["january","february","march","april","may","june","july",
              "august","september","october","november","december"]
    cur_month = None
    cal_month_str = ""
    for e in elems:
        if e.get("_cal_month"):
            cal_month_str = e["_cal_month"].strip().lower()
            break
    if cal_month_str in MONTHS:
        cur_month = MONTHS.index(cal_month_str)
    try:
        tgt_month = int(slots[0]) - 1
    except (ValueError, TypeError):
        return None
    if cur_month is None or not (0 <= tgt_month <= 11):
        return None
    if cur_month != tgt_month:
        nav = names.get("prev") if (tgt_month - cur_month) < 0 else names.get("next")
        if nav is None:
            nav = names.get("prev") or names.get("next")
        if nav is not None:
            return f'click("{nav["bid"]}")'
    try:
        tgt_day = str(int(slots[1]))
    except (ValueError, TypeError):
        return None
    for e in elems:
        if (e.get("role","") in ("gridcell","link","cell")
                and (e.get("name") or "").strip() == tgt_day):
            return f'click("{e["bid"]}")'
    return None


def _to_action(atype, eidx, elems, task_desc="", plan_fill="", gf=None):
    eidx = min(eidx, len(elems)-1)
    # v25 (#B): datepicker month nav takes priority on date tasks
    _dp = _datepicker_action(elems, gf, eidx)
    if _dp is not None:
        return _dp
    el = elems[eidx]
    bid, role, name = el["bid"], el.get("role",""), el.get("name","")
    edit = el.get("editable",False)
    # v24: MUST stay byte-for-byte equivalent to
    # train_miniwob._policy_to_browsergym_action (collection==update). Widened
    # SELECT: checkbox/radio -> check, listbox/combobox -> select_option,
    # else click. Learned fresh in the new run (old ckpt used SELECT=click).
    TYPEABLE = ("textbox","searchbox","input","combobox","spinbutton")
    if atype == 1:
        if role in TYPEABLE or edit:
            ft = _fill_text(task_desc, name, plan_fill, gf, elems=elems, eidx=eidx)
            return f'fill("{bid}", "{ft}")'
        return f'click("{bid}")'
    if atype == 2:
        return "scroll(0, 300)"
    if atype == 3:
        if role in ("checkbox", "radio", "menuitemcheckbox", "menuitemradio"):
            return f'check("{bid}")'
        if role in ("listbox", "combobox"):
            target = ""
            if gf:
                for _k, v in gf.items():
                    if v:
                        target = v
                        break
            target = (target or name).replace('"', "").strip()[:40]
            if target:
                return f'select_option("{bid}", "{target}")'
            return f'click("{bid}")'
        return f'click("{bid}")'
    # atype == 0 (click) and any unexpected value -> click
    return f'click("{bid}")'


def _detect_wp(action, hist, prev_el, curr_el, achieved, clicked_el=None, goal=""):
    wp = []
    if action.startswith('fill(') and "text_entered" not in achieved:
        if not any('fill(' in a for a in hist[:-1]): wp.append("text_entered")
    pb = {e["bid"] for e in prev_el}; cb = {e["bid"] for e in curr_el}
    if len(cb-pb) > 2 and "page_changed" not in achieved: wp.append("page_changed")
    cb2 = [e for e in curr_el if e["role"] in ("button","link")]
    pb2 = [e for e in prev_el if e["role"] in ("button","link")]
    if len(cb2) > len(pb2)+1 and "dialog_appeared" not in achieved: wp.append("dialog_appeared")
    nf = sum(1 for a in hist if 'fill(' in a)
    if nf >= 2 and "form_partial" not in achieved: wp.append("form_partial")
    nc = sum(1 for a in hist[-5:] if 'click(' in a)
    if nc >= 3 and "multi_click" not in achieved: wp.append("multi_click")
    # v25 (group B): mirror train_miniwob._detect_waypoints
    _INTER = {"button","link","checkbox","radio","tab","option","menuitem","treeitem"}
    seq = re.findall(r"button\s+([A-Za-z0-9]+)", goal, re.I)
    if (len(seq) >= 2 and action.startswith("click(") and clicked_el
            and "seq_first" not in achieved):
        nm = (clicked_el.get("name") or "").strip().lower()
        if nm and nm == seq[0].lower(): wp.append("seq_first")
    if action.startswith("click(") and "collapsible_open" not in achieved:
        pi = sum(1 for e in prev_el if e.get("role","") in _INTER)
        ci = sum(1 for e in curr_el if e.get("role","") in _INTER)
        if ci > pi: wp.append("collapsible_open")
    return wp


# ═══════════════════════════════════════════════════════════════════════════════
# PERSISTENT WORKER LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def _worker_loop(wid: int, task_q: mp.Queue, obs_q: mp.Queue,
                 act_q: mp.Queue, res_q: mp.Queue,
                 env_cfg: dict, rf_cfg: dict):
    """
    Runs inside a worker process.
    Waits for tasks on task_q, runs episodes, communicates obs/actions through
    obs_q / act_q, returns results on res_q. Loops until _TAG_STOP received.

    The worker NEVER loads torch/models — all GPU inference happens in main.
    """
    # Ignore SIGINT in workers — main process handles shutdown.
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):
        pass

    import gymnasium as gym
    import browsergym.miniwob  # noqa

    # v25 (#1): real RewardFusion inside the worker. VerifyResult/RewardFusion
    # are torch-free dataclasses, safe to import in the worker process.
    from webagent_rl_plus.reward.reward_fusion import RewardFusion
    from webagent_rl_plus.env.verifier import VerifyResult
    _use_rf = bool(rf_cfg.get("_use_rf", True))
    rf = RewardFusion(rf_cfg, disabled=not _use_rf)

    max_steps = env_cfg.get("max_steps_per_episode", 20)
    dom_k     = env_cfg.get("dom_candidates_k", 64)
    pmax      = env_cfg.get("policy_max_elems", 32)   # v23: must match update time
    tms       = env_cfg.get("step_timeout_s", 10) * 1000
    headless  = env_cfg.get("headless", True)

    print(f"[Worker {wid}] ready", flush=True)

    while True:
        # ── Wait for next task ────────────────────────────────────────────
        try:
            msg = task_q.get(timeout=60)
        except Exception:
            # No task for 60s — stay alive, just loop
            continue

        tag, payload = msg
        if tag == _TAG_STOP:
            print(f"[Worker {wid}] stopping", flush=True)
            break

        task_name    = payload["task_name"]
        seed         = payload["seed"]
        episode_id   = payload["episode_id"]
        episode_uuid = payload["episode_uuid"]   # unique across iterations

        env = None
        try:
            # v23: reward is computed inline (see step loop) — no RewardFusion here.

            # Retry env.reset up to 3 times (Page.goto timeouts)
            env = gym.make(f"browsergym/miniwob.{task_name}",
                           headless=headless, timeout=tms)
            obs = None
            for attempt in range(3):
                try:
                    obs, _ = env.reset(seed=seed)
                    break
                except Exception as e:
                    if attempt < 2:
                        time.sleep(2)
                        try: env.close()
                        except: pass
                        env = gym.make(f"browsergym/miniwob.{task_name}",
                                       headless=headless, timeout=tms)
                    else:
                        raise e

            task_desc = obs.get("goal", "")
            gf        = _goal_fields(task_desc)

            hist, trans, vals = [], [], []
            total_r, success  = 0.0, False
            achieved          = set()
            prev_el           = []
            subgoal           = "Complete the task"
            plan_fill         = ""
            rf.reset()  # v25 (#1): clear waypoint memory between episodes

            for step in range(max_steps):
                # v23: single truncation point (POLICY_MAX_ELEMS). The element
                # the policy points at must index exactly this list at update time.
                elems     = _extract_elements(obs, dom_k)[:pmax]
                dom_texts = [e["text"] for e in elems] or ["[empty page]"]

                # Send observation → coordinator for GPU inference
                obs_q.put((wid, episode_uuid, _TAG_OBS, {
                    "dom_texts":     dom_texts,
                    "task_desc":     task_desc,
                    "step":          step,
                    "achieved_wp":   list(achieved),
                    "action_history":hist[-5:],
                }))

                # Block until coordinator returns action (with per-step timeout)
                try:
                    action_msg = act_q.get(timeout=120)
                except Exception:
                    print(f"[Worker {wid}] action timeout at step {step}", flush=True)
                    break

                if action_msg.get("episode_uuid") != episode_uuid:
                    # Stale action from previous episode — discard and get next
                    # (shouldn't happen with persistent workers, but be safe)
                    continue

                atype    = action_msg["action_type"]
                eidx     = action_msg["element_idx"]
                lp       = action_msg["log_prob"]
                val      = action_msg["value"]
                subgoal  = action_msg.get("subgoal", subgoal)
                plan_fill= action_msg.get("fill_text", plan_fill)
                hidden_in= action_msg.get("hidden")   # v23: pre-step GRU state
                vals.append(val)

                bg_action = _to_action(atype, eidx, elems, task_desc, plan_fill, gf)

                try:
                    nobs, bgr, term, trunc, sinfo = env.step(bg_action)
                except Exception:
                    break

                ti      = sinfo.get("task_info", {})
                done    = term or trunc or bool(ti.get("DONE_GLOBAL", False))
                success = bool(ti.get("DONE_GLOBAL",False) and ti.get("REWARD_GLOBAL",0)>0)
                hist.append(bg_action[:60])

                nel  = _extract_elements(nobs, dom_k) if not done else elems

                _ci = min(eidx, len(elems) - 1)
                _clicked = elems[_ci] if elems else None
                awp = _detect_wp(bg_action, hist, prev_el, nel, achieved,
                                 clicked_el=_clicked, goal=task_desc)
                awp = [w for w in awp if w not in achieved]
                achieved.update(awp)

                # v25 (#1): real RewardFusion.compute() — mirrors train_miniwob.
                # Synthetic VerifyResult from env success; ORM from REWARD_GLOBAL.
                _erg = float(ti.get("REWARD_GLOBAL", 0.0) or 0.0)
                _vr = VerifyResult(
                    r_dom=(1.0 if success else max(0.0, _erg)),
                    success=success,
                    passed=(["env_success"] if success else []),
                    failed=([] if success else ["env_success"]),
                )
                _rc = rf.compute(
                    verify_result=_vr,
                    orm_score=(1.0 if success else max(0.0, _erg)),
                    action_text=bg_action[:60],
                    action_history=hist,
                    waypoints_achieved=list(awp),
                    is_timeout=bool(trunc and not success),
                    is_terminal_fail=bool(done and not success),
                )
                sr = _rc.total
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
                    "hidden":      hidden_in,   # v23: pre-step GRU state for PPO replay
                })
                prev_el = elems
                obs     = nobs
                if done:
                    break

            res_q.put((wid, episode_uuid, _TAG_DONE, {
                "transitions":    trans,
                "total_reward":   total_r,
                "success":        success,
                "n_steps":        len(trans),
                "value_variance": float(np.var(vals)) if vals else 0.0,
                "task_id":        task_name,
                "action_history": hist,
            }))

        except Exception as e:
            tb = traceback.format_exc()
            print(f"[Worker {wid}] episode error ({task_name}): {e}", flush=True)
            res_q.put((wid, episode_uuid, _TAG_ERROR,
                       f"{task_name}: {e}\n{tb}"))
        finally:
            # ── CRITICAL: always close env to release Playwright FDs ─────
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
                env = None

    # Worker exiting cleanly — no orphaned FDs
    print(f"[Worker {wid}] exit", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# WORKER POOL  (instantiate once, reuse across all iterations)
# ═══════════════════════════════════════════════════════════════════════════════

class WorkerPool:
    """
    Manages N persistent browser-worker processes.

    Each worker lives for the entire training run.
    Tasks are dispatched via task_q; results come back via res_q.
    Per-worker action queues eliminate head-of-line blocking.

    Usage:
        pool = WorkerPool(n_workers=4, env_cfg=..., rf_cfg=...)
        results = pool.collect(tasks, policy, planner, cfg, device, seed)
        pool.shutdown()
    """

    def __init__(self, n_workers: int, env_cfg: dict, rf_cfg: dict):
        self.n = n_workers
        ctx = mp.get_context("spawn")

        self._task_q  = ctx.Queue()           # main → any worker
        self._obs_q   = ctx.Queue()           # any worker → main
        self._res_q   = ctx.Queue()           # any worker → main (results)
        # Per-worker act queues so workers don't steal each other's actions
        self._act_qs  = [ctx.Queue() for _ in range(n_workers)]

        self._procs: List[mp.Process] = []
        for wid in range(n_workers):
            p = ctx.Process(
                target=_worker_loop,
                daemon=True,
                args=(wid, self._task_q, self._obs_q,
                      self._act_qs[wid], self._res_q,
                      env_cfg, rf_cfg),
            )
            p.start()
            self._procs.append(p)

        self._alive = True
        # Register cleanup so shutdown() is always called on interpreter exit
        atexit.register(self.shutdown)

    # ── public: collect one batch of episodes ────────────────────────────────

    def collect(
        self,
        tasks,
        policy,
        planner,
        cfg: dict,
        device,
        base_seed: int,
        episode_id_start: int = 0,
        planner_call_freq: int = 5,
        total_timeout: float = 600.0,
        worker_timeout: float = 120.0,
    ) -> List[Dict]:
        """
        Dispatch len(tasks) episodes to idle workers, coordinate inference,
        and return results.  Blocks until all episodes finish or timeout.
        """
        if not self._alive:
            raise RuntimeError("WorkerPool has been shut down")

        import uuid as _uuid

        n = len(tasks)
        rf_cfg  = cfg["reward"]
        llm_cfg = cfg.get("llm", {})
        planner_freq = llm_cfg.get("planner_call_freq", planner_call_freq)

        # Generate unique IDs so we can match obs/actions across concurrent episodes
        episode_uuids = [str(_uuid.uuid4())[:8] for _ in range(n)]

        # Map uuid → worker id (populated when first obs arrives)
        uuid_to_wid: Dict[str, int] = {}
        wid_to_uuid: Dict[int, str] = {}

        # Dispatch tasks to workers
        for i, task in enumerate(tasks):
            self._task_q.put((_TAG_TASK, {
                "task_name":    task.task_id,
                "seed":         base_seed + i,
                "episode_id":   episode_id_start + i,
                "episode_uuid": episode_uuids[i],
            }))

        active_uuids = set(episode_uuids)
        results: Dict[str, Any] = {}
        subgoals:   Dict[str, str]   = {}
        fill_texts: Dict[str, str]   = {}
        # v23: per-episode GRU hidden state. Workers hold no torch, so the
        # recurrent state lives here and travels to the worker inside each
        # action message (pre-step) to be stored in the transition.
        hidden_states: Dict[str, Any] = {}

        policy.eval()

        collection_start = time.monotonic()
        worker_last_seen: Dict[str, float] = {u: collection_start for u in episode_uuids}

        # ── Coordinator event loop ────────────────────────────────────────────
        while active_uuids:
            now = time.monotonic()

            # Hard total timeout
            if now - collection_start > total_timeout:
                print(f"[Coordinator] Total timeout ({total_timeout}s) — "
                      f"dropping {len(active_uuids)} episodes", flush=True)
                active_uuids.clear()
                break

            # Per-episode timeout — a worker that hasn't sent anything in
            # worker_timeout seconds is probably stuck in Playwright; discard.
            for u in list(active_uuids):
                if now - worker_last_seen[u] > worker_timeout:
                    wid = uuid_to_wid.get(u, -1)
                    print(f"[Coordinator] Episode {u} (worker {wid}) "
                          f"timeout ({worker_timeout}s) — discarding", flush=True)
                    active_uuids.discard(u)

            # Drain finished results (non-blocking)
            while True:
                try:
                    wid, uuid, tag, data = self._res_q.get_nowait()
                except Exception:
                    break
                if tag == _TAG_DONE:
                    results[uuid] = data
                else:
                    print(f"[Worker {wid}] ERROR: {data}", flush=True)
                    results[uuid] = None
                active_uuids.discard(uuid)
                hidden_states.pop(uuid, None)  # v23: free finished episode state

            if not active_uuids:
                break

            # Wait for next observation (2s timeout so we can re-check above)
            try:
                wid, uuid, tag, obs_data = self._obs_q.get(timeout=2.0)
            except Exception:
                continue

            if tag != _TAG_OBS or uuid not in active_uuids:
                continue

            # Register worker-uuid mapping on first obs
            uuid_to_wid[uuid] = wid
            wid_to_uuid[wid]  = uuid
            worker_last_seen[uuid] = time.monotonic()

            dom_texts = obs_data["dom_texts"]
            step      = obs_data["step"]

            # Planner (sequential; shares GPU)
            if step % planner_freq == 0:
                try:
                    plan = planner.plan(
                        task_desc=obs_data["task_desc"],
                        dom_text="\n".join(dom_texts[:32]),
                        completed_waypoints=obs_data.get("achieved_wp", []),
                        action_history=obs_data.get("action_history", []),
                    )
                    subgoals[uuid]   = plan.next_subgoal
                    fill_texts[uuid] = plan.skill_params.get("fill_text", "")
                    _sk = getattr(plan, "skill", "") or ""
                    if _sk and _sk not in ("none", "click_button"):
                        subgoals[uuid] = f"[{_sk}] {subgoals[uuid]}"
                except Exception as e:
                    print(f"[Coordinator] Planner error: {e}", flush=True)

            sg = subgoals.get(uuid, "Complete the task")

            # v23: recurrent inference. Feed the episode's current hidden state,
            # snapshot it BEFORE the step (this is what produced the action), and
            # advance the stored state with the returned new_hidden.
            h_in = hidden_states.get(uuid)  # None on first step → policy inits zeros
            with torch.no_grad():
                act = policy.act(dom_texts, sg, hidden=h_in)
            new_h = act.get("new_hidden")
            if new_h is not None:
                hidden_states[uuid] = new_h.detach()
            pre_step_hidden = h_in.detach().cpu() if h_in is not None else None

            # Route action back to the specific worker
            self._act_qs[wid].put({
                "episode_uuid": uuid,
                "action_type":  act["action_type"],
                "element_idx":  act["element_idx"],
                "log_prob":     act["log_prob"].item(),
                "value":        act["value"].item(),
                "subgoal":      sg,
                "fill_text":    fill_texts.get(uuid, ""),
                "hidden":       pre_step_hidden,
            })

        # Return results in original task order, skipping failed episodes
        ordered = []
        for u in episode_uuids:
            r = results.get(u)
            if r is not None:
                ordered.append(r)
        return ordered

    # ── public: graceful shutdown ─────────────────────────────────────────────

    def shutdown(self, timeout: float = 10.0):
        """Send stop signal to all workers and join them."""
        if not self._alive:
            return
        self._alive = False
        for _ in self._procs:
            self._task_q.put((_TAG_STOP, {}))
        for p in self._procs:
            p.join(timeout=timeout)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        self._procs.clear()
        print("[WorkerPool] all workers stopped", flush=True)

    def is_alive(self) -> bool:
        return self._alive and any(p.is_alive() for p in self._procs)

    # ── health check: restart dead workers ───────────────────────────────────

    def ensure_alive(self, env_cfg: dict, rf_cfg: dict):
        """Restart any worker that has died unexpectedly (crash recovery)."""
        if not self._alive:
            return
        ctx = mp.get_context("spawn")
        for wid, p in enumerate(self._procs):
            if not p.is_alive():
                print(f"[WorkerPool] restarting dead worker {wid}", flush=True)
                p.terminate()
                new_p = ctx.Process(
                    target=_worker_loop,
                    daemon=True,
                    args=(wid, self._task_q, self._obs_q,
                          self._act_qs[wid], self._res_q,
                          env_cfg, rf_cfg),
                )
                new_p.start()
                self._procs[wid] = new_p


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL POOL + BACKWARD-COMPAT WRAPPER
# ═══════════════════════════════════════════════════════════════════════════════

_global_pool: Optional[WorkerPool] = None
_global_pool_cfg: dict = {}


def _get_or_create_pool(n_workers: int, env_cfg: dict, rf_cfg: dict) -> WorkerPool:
    """
    Returns the existing module-level WorkerPool if it matches the requested
    worker count and is still alive; otherwise creates a new one.

    This is called from collect_episodes_parallel on every iteration — the
    first call pays the spawn cost (~2s per worker), subsequent calls are free.
    """
    global _global_pool, _global_pool_cfg
    need_new = (
        _global_pool is None
        or not _global_pool.is_alive()
        or _global_pool_cfg.get("n_workers") != n_workers
    )
    if need_new:
        if _global_pool is not None:
            _global_pool.shutdown()
        _global_pool = WorkerPool(n_workers, env_cfg, rf_cfg)
        _global_pool_cfg = {"n_workers": n_workers}
    else:
        # Restart any individually-crashed workers
        _global_pool.ensure_alive(env_cfg, rf_cfg)
    return _global_pool


def collect_episodes_parallel(
    tasks,
    policy,
    planner,
    cfg: dict,
    device,
    base_seed: int,
    episode_id_start: int = 0,
) -> List[Dict]:
    """
    Drop-in replacement for the old spawn-per-iteration version.
    train_miniwob.py calls this exactly as before — no changes needed there.

    On the first call the pool is created (workers spawn once).
    On every subsequent call the existing pool is reused — no new processes,
    no new FD leaks.
    """
    n = len(tasks)
    env_cfg = cfg["env"]
    rf_cfg  = dict(cfg["reward"])  # copy so we can annotate
    rf_cfg["_use_rf"] = bool(cfg.get("use_reward_fusion", True))  # v25 (#1)
    llm_cfg = cfg.get("llm", {})
    # v23: fixed worker count from config — NOT len(tasks). Sizing the pool by
    # the per-iteration task count caused the pool to be torn down and respawned
    # whenever that count changed.
    n_workers = max(1, int(env_cfg.get("n_parallel_envs",
                       cfg.get("n_parallel_envs", 4))))

    if n <= 1:
        # Sequential path — no pool overhead for single episodes
        try:
            from train_miniwob import run_episode
        except ImportError:
            print("WARNING: could not import run_episode from train_miniwob", flush=True)
            return []

        use_rf = cfg.get("use_reward_fusion", True)
        results = []
        for i, task in enumerate(tasks):
            try:
                r = run_episode(
                    task.task_id, policy, planner, rf_cfg, env_cfg,
                    llm_cfg, device, base_seed + i, use_rf,
                )
                results.append(r)
            except Exception as e:
                print(f"[sequential] Episode failed [{task.task_id}]: {e}", flush=True)
        return results

    pool = _get_or_create_pool(n_workers, env_cfg, rf_cfg)

    return pool.collect(
        tasks=tasks,
        policy=policy,
        planner=planner,
        cfg=cfg,
        device=device,
        base_seed=base_seed,
        episode_id_start=episode_id_start,
        planner_call_freq=llm_cfg.get("planner_call_freq", 5),
    )
