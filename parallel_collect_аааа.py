"""parallel_collect.py — Parallel browsers + centralized GPU inference.

Workers (CPU): run Chromium, parse AXTree, compute rewards
Main (GPU): policy.act(), planner.plan()

Usage in train_miniwob.py:
    from parallel_collect import collect_episodes_parallel
    results = collect_episodes_parallel(tasks, policy, planner, cfg, device, seed)
"""

from __future__ import annotations

import multiprocessing as mp
import os
import re
import traceback

import numpy as np
import torch

MSG_OBS = "obs"
MSG_ACTION = "action"
MSG_DONE = "done"
MSG_ERROR = "error"


# ═══════════════════════════════════════════════════════════════════════════════
# WORKER-SIDE HELPERS (no torch, no models)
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
                       "clickable":click,"editable":edit,"focusable":focus})
        if len(elems) >= max_elements:
            break
    return elems or [{"bid":"0","role":"generic","name":"","text":"[empty]",
                       "clickable":False,"editable":False,"focusable":False}]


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
    return fields


def _fill_text(task_desc, el_name="", plan_fill="", gf=None, elems=None, eidx=None):
    el = el_name.lower()

    # ── Priority 1: field-specific matches from goal_fields ──────────────
    if gf:
        # Password field → must use password from goal, never plan_fill
        if "password" in el or "pass" in el:
            for k in ("password", "pass"):
                if k in gf: return gf[k]
        # Username/login/email field → must use username from goal
        if any(x in el for x in ("user", "login", "email")):
            for k in ("username", "user", "login", "email"):
                if k in gf: return gf[k]
        # Exact key match in element name (skip if name is empty!)
        if el.strip():
            for k, v in gf.items():
                if k in el or el in k: return v
        # Date/time fields
        if "date" in el:
            for k, v in gf.items():
                if "date" in k: return v
        if "time" in el:
            for k, v in gf.items():
                if "time" in k: return v

    # ── Priority 1b: POSITIONAL matching for empty-name textboxes ────────
    # When element name is empty (like login-user), determine which textbox
    # this is (1st, 2nd, ...) and map to goal_fields by position.
    # 1st textbox → username, 2nd textbox → password
    if gf and elems is not None and eidx is not None and not el.strip():
        TEXTBOX_ROLES = {"textbox", "searchbox", "input", "combobox"}
        textbox_bids = []
        for e in elems:
            r = e.get("role", "")
            if r in TEXTBOX_ROLES or e.get("editable", False):
                textbox_bids.append(e["bid"])
        current_bid = elems[min(eidx, len(elems)-1)]["bid"]
        if current_bid in textbox_bids:
            pos = textbox_bids.index(current_bid)
            # Map position to goal_fields: username first, password second
            ordered_keys = []
            for k in ("username", "user", "login", "email"):
                if k in gf:
                    ordered_keys.append(k)
                    break
            for k in ("password", "pass"):
                if k in gf:
                    ordered_keys.append(k)
                    break
            # Add remaining keys
            for k in gf:
                if k not in ordered_keys:
                    ordered_keys.append(k)
            if pos < len(ordered_keys):
                return gf[ordered_keys[pos]]

    # ── Priority 2: planner fill_text (for generic/unnamed fields) ───────
    if plan_fill and plan_fill not in ("", "test", "null", "None"):
        return plan_fill

    # ── Priority 3: remaining goal_fields (positional fallback) ──────────
    if gf:
        for k in sorted(gf):
            if k.startswith("text_"): return gf[k]
        if gf: return list(gf.values())[0]

    # ── Priority 4: regex from task description ──────────────────────────
    td = task_desc.lower()
    if "password" in el:
        m = re.search(r"password\s*[:\s]*['\"]([^'\"]+)['\"]", td)
        if m: return m.group(1)
    if any(x in el for x in ("user", "login", "email")):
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


def _to_action(atype, eidx, elems, task_desc="", plan_fill="", gf=None):
    eidx = min(eidx, len(elems)-1)
    el = elems[eidx]
    bid,role,name = el["bid"],el.get("role",""),el.get("name","")
    edit = el.get("editable",False)
    if atype == 0: return f'click("{bid}")'
    if atype == 1:
        if role in ("textbox","searchbox","input","combobox","spinbutton") or edit:
            ft = _fill_text(task_desc, name, plan_fill, gf, elems=elems, eidx=eidx)
            return f'fill("{bid}", "{ft}")'
        return f'click("{bid}")'
    if atype == 2: return "scroll(0, 300)"
    if atype == 3:
        if role in ("option","menuitem","tab","radio","checkbox"):
            return f'click("{bid}")'
        return 'press("Enter")'
    return "noop()"


def _detect_wp(action, hist, prev_el, curr_el, achieved):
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
    return wp


# ═══════════════════════════════════════════════════════════════════════════════
# WORKER PROCESS
# ═══════════════════════════════════════════════════════════════════════════════

def _worker(wid, task_name, seed, episode_id, env_cfg, rf_cfg,
            obs_q, act_q, res_q):
    """Browser worker. No torch, no GPU models."""
    env = None
    try:
        import gymnasium as gym
        import browsergym.miniwob  # noqa
        from webagent_rl_plus.reward.reward_fusion import RewardFusion
        from webagent_rl_plus.env.verifier import VerifyResult

        max_steps = env_cfg.get("max_steps_per_episode", 20)
        dom_k = env_cfg.get("dom_candidates_k", 64)
        tms = env_cfg.get("step_timeout_s", 10) * 1000

        env = gym.make(f"browsergym/miniwob.{task_name}",
                       headless=env_cfg.get("headless",True), timeout=tms)
        rf = RewardFusion(rf_cfg, disabled=False)
        rf.reset()

        # Retry env.reset up to 3 times (Page.goto timeouts)
        obs = None
        for _attempt in range(3):
            try:
                obs, _ = env.reset(seed=seed)
                break
            except Exception as e:
                if _attempt < 2:
                    import time; time.sleep(2)
                    try: env.close()
                    except: pass
                    env = gym.make(f"browsergym/miniwob.{task_name}",
                                   headless=env_cfg.get("headless",True), timeout=tms)
                else:
                    raise e
        task_desc = obs.get("goal", "")
        gf = _goal_fields(task_desc)

        hist, trans, vals = [], [], []
        total_r, success = 0.0, False
        achieved = set()
        prev_el = []
        subgoal = "Complete the task"
        plan_fill = ""

        for step in range(max_steps):
            elems = _extract_elements(obs, dom_k)[:32]
            dom_texts = [e["text"] for e in elems] or ["[empty page]"]

            # Send obs → main for GPU inference
            obs_q.put((wid, MSG_OBS, {
                "dom_texts": dom_texts[:32],
                "task_desc": task_desc,
                "step": step,
                "achieved_wp": list(achieved),
                "action_history": hist[-5:],
            }))

            # Wait for action from main
            msg = act_q.get(timeout=120)
            atype = msg["action_type"]
            eidx = msg["element_idx"]
            lp = msg["log_prob"]
            val = msg["value"]
            subgoal = msg.get("subgoal", subgoal)
            plan_fill = msg.get("fill_text", plan_fill)
            vals.append(val)

            bg_action = _to_action(atype, eidx, elems, task_desc, plan_fill, gf)

            try:
                nobs, bgr, term, trunc, sinfo = env.step(bg_action)
            except Exception:
                break

            ti = sinfo.get("task_info", {})
            done = term or trunc or bool(ti.get("DONE_GLOBAL", False))
            success = bool(ti.get("DONE_GLOBAL",False) and ti.get("REWARD_GLOBAL",0)>0)
            hist.append(bg_action[:60])

            # Dense reward (same as v22 run_episode)
            orm = float(max(0,min(1, ti.get("REWARD_GLOBAL",bgr)))) if done else 0.0
            nel = _extract_elements(nobs, dom_k) if not done else elems
            lerr = nobs.get("last_action_error","") if not done else ""

            if done and success: dp = 1.0
            elif done and not success: dp = -0.1
            elif lerr: dp = -0.02
            elif bg_action == "noop()": dp = -0.02
            else: dp = -0.005

            vr = VerifyResult(
                r_dom=dp if not (done and success) else 0.0,
                success=success,
                passed=["task_success"] if success else (["dom_changed"] if dp>0 else []),
                failed=[] if success else ["task_success"],
            )
            awp = _detect_wp(bg_action, hist, prev_el, nel, achieved)
            achieved.update(awp)
            rc = rf.compute(vr, orm, bg_action[:60], hist, awp, trunc and not term)
            sr = rc.total
            total_r += sr

            trans.append({
                "dom_texts": dom_texts[:32], "subgoal_text": subgoal,
                "action_type": atype, "element_idx": eidx,
                "log_prob": lp, "value": val, "reward": sr,
                "done": done, "episode_id": episode_id, "task_id": task_name,
            })
            prev_el = elems
            obs = nobs
            if done: break

        res_q.put((wid, MSG_DONE, {
            "transitions": trans, "total_reward": total_r,
            "success": success, "n_steps": len(trans),
            "value_variance": float(np.var(vals)) if vals else 0.0,
            "task_id": task_name, "action_history": hist,
        }))
    except Exception as e:
        res_q.put((wid, MSG_ERROR, f"{task_name}: {e}\n{traceback.format_exc()}"))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN COORDINATOR
# ═══════════════════════════════════════════════════════════════════════════════

def collect_episodes_parallel(tasks, policy, planner, cfg, device,
                               base_seed, episode_id_start=0):
    """Parallel collection: N browsers + 1 GPU for inference.

    Each worker sends observations, main runs policy.act() + planner.plan(),
    sends actions back. Workers never load torch/models.
    """
    n = len(tasks)
    if n <= 1:
        # Fallback — import from the same module or run inline
        from train_miniwob import run_episode
        results = []
        env_cfg = cfg["env"]
        rf_cfg = cfg["reward"]
        llm_cfg = cfg.get("llm", {})
        for i, task in enumerate(tasks):
            try:
                r = run_episode(task.task_id, policy, planner, rf_cfg, env_cfg,
                                llm_cfg, device, base_seed+i, episode_id_start+i)
                results.append(r)
            except Exception as e:
                print(f"Episode failed [{task.task_id}]: {e}")
        return results

    env_cfg = cfg["env"]
    rf_cfg = cfg["reward"]
    llm_cfg = cfg.get("llm", {})
    planner_freq = llm_cfg.get("planner_call_freq", 10)

    ctx = mp.get_context("spawn")
    obs_q = ctx.Queue()
    act_qs = {i: ctx.Queue() for i in range(n)}
    res_q = ctx.Queue()

    # Start workers
    procs = []
    for i, task in enumerate(tasks):
        p = ctx.Process(
            target=_worker, daemon=True,
            args=(i, task.task_id, base_seed+i, episode_id_start+i,
                  env_cfg, rf_cfg, obs_q, act_qs[i], res_q),
        )
        p.start()
        procs.append(p)

    active = set(range(n))
    results = {}
    subgoals = {}
    fill_texts = {}

    policy.eval()

    # Per-worker timeout tracking
    import time as _time
    worker_last_seen = {i: _time.monotonic() for i in range(n)}
    WORKER_TIMEOUT = 120  # kill worker if silent for 2 minutes
    TOTAL_TIMEOUT = 600   # abort entire collection after 10 minutes

    collection_start = _time.monotonic()

    while active:
        now = _time.monotonic()

        # Total timeout — abort everything
        if now - collection_start > TOTAL_TIMEOUT:
            print(f"[COORDINATOR] Total timeout ({TOTAL_TIMEOUT}s) — aborting {len(active)} active workers")
            for wid in list(active):
                active.discard(wid)
            break

        # Per-worker timeout — kill hung workers
        for wid in list(active):
            if now - worker_last_seen[wid] > WORKER_TIMEOUT:
                print(f"[COORDINATOR] Worker {wid} timeout ({WORKER_TIMEOUT}s) — killing")
                try:
                    procs[wid].terminate()
                except Exception:
                    pass
                active.discard(wid)

        # Drain finished workers
        while not res_q.empty():
            try:
                wid, mt, data = res_q.get_nowait()
                if mt == MSG_DONE:
                    results[wid] = data
                else:
                    print(f"[Worker {wid}] ERROR: {data}")
                    results[wid] = None
                active.discard(wid)
            except:
                break
        if not active:
            break

        # Get next observation request
        try:
            wid, mt, od = obs_q.get(timeout=2.0)
        except:
            continue
        if mt != MSG_OBS:
            continue

        worker_last_seen[wid] = _time.monotonic()

        dom_texts = od["dom_texts"]
        step = od["step"]

        # Planner (sequential — shares GPU with policy)
        if step % planner_freq == 0:
            plan = planner.plan(
                task_desc=od["task_desc"],
                dom_text="\n".join(dom_texts[:32]),
                completed_waypoints=od.get("achieved_wp", []),
                action_history=od.get("action_history", []),
            )
            subgoals[wid] = plan.next_subgoal
            fill_texts[wid] = plan.skill_params.get("fill_text", "")

        sg = subgoals.get(wid, "Complete the task")

        # GPU inference
        with torch.no_grad():
            act = policy.act(dom_texts, sg, hidden=None)

        act_qs[wid].put({
            "action_type": act["action_type"],
            "element_idx": act["element_idx"],
            "log_prob": act["log_prob"].item(),
            "value": act["value"].item(),
            "subgoal": sg,
            "fill_text": fill_texts.get(wid, ""),
        })

    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()

    return [results[i] for i in sorted(results) if results.get(i) is not None]
