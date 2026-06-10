"""Does keyboard input work on the shared-bid date spinbutton?
Try: click to focus, keyboard_type the number, keyboard_press ArrowRight/Tab
to move to next subfield. Read values from raw axtree to verify."""
import sys
sys.path.insert(0, "/workspace/webagent_rl_plus")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa
import re

def vals(obs):
    out={}
    for n in obs["axtree_object"]["nodes"]:
        if n.get("role",{}).get("value","")=="spinbutton":
            v=n.get("value",{})
            out[n.get("name",{}).get("value","")]=v.get("value") if isinstance(v,dict) else v
    return out

env=gym.make("browsergym/miniwob.enter-date",headless=True)
obs,_=env.reset(seed=0)
g=obs.get("goal","")
m=re.search(r'(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})',g)
mm,dd,yy=m.group(1),m.group(2),m.group(3)
print(f"GOAL M={mm} D={dd} Y={yy}")
els=T._extract_bg_elements(obs,max_elements=48)
sb=next((e for e in els if e.get("role")=="spinbutton"),None)
bid=sb["bid"]

def step(a):
    global obs
    try:
        obs,r,t,_,_=env.step(a); return r,t
    except Exception as e:
        print(f"   ERR {a[:30]}: {type(e).__name__} {str(e)[:40]}"); return 0,False

print("start:",vals(obs))
# focus
step(f'click("{bid}")')
# type month, arrow right, day, arrow right, year
for label,val in [("M",mm),("D",dd),("Y",yy)]:
    step(f'keyboard_type("{val}")')
    print(f"after type {label}={val}:",vals(obs))
    step('keyboard_press("ArrowRight")')
# submit
els2=T._extract_bg_elements(obs,max_elements=48)
sub=next((e for e in els2 if (e.get('name') or '').strip().lower()=='submit'),None)
if sub:
    r,t=step(f'click("{sub["bid"]}")')
    print(f"SUBMIT -> reward={r:.2f} {'SUCCESS' if r>0 else 'fail'}")
env.close()
