"""Find WHY month reading dies after ~10 nav clicks."""
import sys
sys.path.insert(0, "/workspace/webagent_rl_plus")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa
import re

env = gym.make("browsergym/miniwob.choose-date", headless=True)
obs, _ = env.reset(seed=0)
goal = obs.get("goal","")
m = re.search(r"(\d{2})/(\d{2})/(\d{4})", goal)
gf = {"_slots":[m.group(1),m.group(2),m.group(3)]}
print(f"GOAL {goal[:40]} slots={gf['_slots']}")
MONTHS=["january","february","march","april","may","june","july","august","september","october","november","december"]
for step in range(14):
    els = T._extract_bg_elements(obs, max_elements=48)
    # how many elements? is month among them? how many "prev"/month nodes in RAW?
    cm = next((e.get("_cal_month") for e in els if e.get("_cal_month")), "")
    n_els = len(els)
    # count raw month nodes
    raw_months = []
    for node in obs["axtree_object"]["nodes"]:
        nm_obj = node.get("name",{})
        nm = nm_obj.get("value","") if isinstance(nm_obj,dict) else str(nm_obj)
        if nm.strip().lower() in MONTHS:
            raw_months.append(nm.strip())
    n_prev = sum(1 for e in els if (e.get("name") or "").strip().lower()=="prev")
    dom_texts=[e["text"] for e in els]
    dec = T._datepicker_action(els, dom_texts, gf, {"action_type":3,"element_idx":0,"new_hidden":None})
    print(f"s{step}: n_els={n_els} _cal_month={cm!r} raw_months={raw_months} n_prev_in_els={n_prev} -> {dec}")
    if dec is None or dec=="noop": break
    obs,_,_,_,_ = env.step(dec)
env.close()
