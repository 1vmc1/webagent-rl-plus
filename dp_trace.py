"""Trace what datepicker computes on the REAL choose-date DOM, step by step."""
import sys
sys.path.insert(0, "/workspace")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa

env = gym.make("browsergym/miniwob.choose-date", headless=True)
obs, _ = env.reset(seed=0)
gf = {"_slots": ["03", "17", "2016"]}  # March 17
print("GOAL: select 03/17/2016")
for step in range(6):
    els = T._extract_bg_elements(obs, max_elements=48)
    names = {(e.get("name") or "").strip().lower(): e for e in els}
    cal_open = ("prev" in names or "next" in names)
    cm = next((e.get("_cal_month") for e in els if e.get("_cal_month")), "")
    # what does datepicker decide? fake act_out pointing at a gridcell
    gi = next((i for i,e in enumerate(els) if e.get("role")=="gridcell"), 0)
    act_out = {"action_type":3, "element_idx":gi, "new_hidden":None}
    dom_texts=[e["text"] for e in els]
    decision = T._datepicker_action(els, dom_texts, gf, act_out)
    prev_bid = names.get("prev",{}).get("bid") if "prev" in names else None
    print(f"s{step}: cal_open={cal_open} month={cm!r} prev_bid={prev_bid} -> datepicker={decision}")
    if decision is None:
        print(f"      (datepicker passed; would let policy act)")
        break
    obs,_,_,_,_ = env.step(decision)
env.close()
