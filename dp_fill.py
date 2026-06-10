"""Test if choose-date textbox accepts a full date string via fill (no nav)."""
import sys
sys.path.insert(0, "/workspace/webagent_rl_plus")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa
import re

env = gym.make("browsergym/miniwob.choose-date", headless=True)
FORMATS = ["{m}/{d}/{y}", "{y}-{m}-{d}", "{m}/{d}/{y}"]  # try common ones
for fmt in ["{m}/{d}/{y}", "{mm}/{dd}/{y}", "{y}-{mm}-{dd}"]:
    obs,_ = env.reset(seed=0)
    goal = obs.get("goal","")
    mt = re.search(r"(\d{2})/(\d{2})/(\d{4})", goal)
    mm,dd,y = mt.group(1),mt.group(2),mt.group(3)
    m,d = str(int(mm)), str(int(dd))
    datestr = fmt.format(m=m,d=d,y=y,mm=mm,dd=dd)
    els = T._extract_bg_elements(obs, max_elements=48)
    tb = next((e for e in els if e.get("role")=="textbox"), None)
    print(f"\nformat {fmt!r} -> date string {datestr!r}")
    obs,r,term,_,_ = env.step(f'fill("{tb["bid"]}", "{datestr}")')
    # then submit
    els2 = T._extract_bg_elements(obs, max_elements=48)
    sub = next((e for e in els2 if (e.get("name") or "").strip().lower()=="submit"), None)
    if sub:
        obs,r,term,_,_ = env.step(f'click("{sub["bid"]}")')
        print(f"  after fill+submit: reward={r:.2f} term={term} -> {'SUCCESS' if r>0 else 'fail'}")
    else:
        print("  no submit found")
env.close()
