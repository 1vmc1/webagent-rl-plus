"""Test: click spinbutton to focus, THEN fill; also test arrow-key increments."""
import sys
sys.path.insert(0, "/workspace/webagent_rl_plus")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa
import re

def show_value(env, obs):
    # try to read current spinbutton value from raw axtree
    for n in obs["axtree_object"]["nodes"]:
        if n.get("role",{}).get("value","")=="spinbutton":
            v=n.get("value",{})
            print("     spinbutton value:", v.get("value") if isinstance(v,dict) else v, "name:", n.get("name",{}).get("value",""))

# Method: click field, fill, click field, fill (does click move between subfields?)
env=gym.make("browsergym/miniwob.enter-date",headless=True)
obs,_=env.reset(seed=0)
g=obs.get("goal","")
m=re.search(r'(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})',g)
mm,dd,yy=m.group(1),m.group(2),m.group(3)
print(f"GOAL {g[:40]} -> M={mm} D={dd} Y={yy}")
els=T._extract_bg_elements(obs,max_elements=48)
sb=next((e for e in els if e.get("role")=="spinbutton"),None)
bid=sb["bid"]
print("spinbutton bid:",bid)
print("BEFORE:"); show_value(env,obs)
# click then fill month
obs,r,t,_,_=env.step(f'click("{bid}")')
obs,r,t,_,_=env.step(f'fill("{bid}", "{mm}")')
print("after click+fill month:"); show_value(env,obs)
# does a second fill go to day or overwrite?
obs,r,t,_,_=env.step(f'fill("{bid}", "{dd}")')
print("after fill day:"); show_value(env,obs)
env.close()

# Method 2: raw axtree — how many spinbuttons really, what bids in RAW (not extracted)?
print("\n=== RAW axtree spinbuttons (real bids) ===")
env=gym.make("browsergym/miniwob.enter-date",headless=True)
obs,_=env.reset(seed=0)
for n in obs["axtree_object"]["nodes"]:
    if n.get("role",{}).get("value","")=="spinbutton":
        print("  bid:",n.get("browsergym_id"),"name:",n.get("name",{}).get("value",""))
env.close()
