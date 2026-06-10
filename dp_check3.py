"""Verify full datepicker now reads month and navigates."""
import sys
sys.path.insert(0, "/workspace")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa

env = gym.make("browsergym/miniwob.choose-date", headless=True)
obs, _ = env.reset(seed=0)
els = T._extract_bg_elements(obs, max_elements=48)
tb = next((e for e in els if e.get("role") == "textbox"), None)
print("GOAL slots expected: 03/17/2016")
obs, _, _, _, _ = env.step(f'click("{tb["bid"]}")')
els2 = T._extract_bg_elements(obs, max_elements=48)
# check _cal_month is attached
cm = next((e.get("_cal_month") for e in els2 if e.get("_cal_month")), "")
print("_cal_month read:", repr(cm))
# simulate datepicker decision: goal march(03), day 17
gf = {"_slots": ["03", "17", "2016"]}
dom_texts = [e["text"] for e in els2]
# fake act_out pointing at some day cell
act_out = {"action_type": 3, "element_idx": next((i for i,e in enumerate(els2) if e.get("role")=="gridcell"), 0), "new_hidden": None}
action = T._datepicker_action(els2, dom_texts, gf, act_out)
print("datepicker decision (December→March, expect click Prev):", action)
env.close()
