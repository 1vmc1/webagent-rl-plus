"""Test REAL action set: press(bid,key), focus+fill, ArrowUp increments.
spinbutton with shared bid — try the actions that actually exist."""
import sys
sys.path.insert(0, "/workspace/webagent_rl_plus")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa
import re

def vals(obs):
    out=[]
    for n in obs["axtree_object"]["nodes"]:
        if n.get("role",{}).get("value","")=="spinbutton":
            v=n.get("value",{})
            out.append((n.get("name",{}).get("value",""), v.get("value") if isinstance(v,dict) else v))
    return out

def fresh():
    env=gym.make("browsergym/miniwob.enter-date",headless=True)
    obs,_=env.reset(seed=0)
    return env,obs

# --- Method A: focus then press digits then Tab ---
print("=== A: focus + press digits + Tab ===")
env,obs=fresh()
g=obs.get("goal","");m=re.search(r'(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})',g)
mm,dd,yy=m.group(1),m.group(2),m.group(3)
els=T._extract_bg_elements(obs,max_elements=48)
bid=next((e["bid"] for e in els if e.get("role")=="spinbutton"),None)
def st(a):
    global obs
    try: obs,r,t,_,_=env.step(a);return r,t
    except Exception as e: print("  ERR",a[:25],str(e)[:40]);return 0,0
st(f'focus("{bid}")')
for lab,v in [("M",mm),("D",dd),("Y",yy)]:
    for ch in v: st(f'press("{bid}", "{ch}")')
    print(f"  after {lab}={v}:",vals(obs))
    st(f'press("{bid}", "Tab")')
env.close()

# --- Method B: ArrowUp increments (press Up N times for value N) ---
print("=== B: ArrowUp x N ===")
env,obs=fresh()
els=T._extract_bg_elements(obs,max_elements=48)
bid=next((e["bid"] for e in els if e.get("role")=="spinbutton"),None)
def st2(a):
    global obs
    try: obs,r,t,_,_=env.step(a);return r,t
    except: return 0,0
st2(f'focus("{bid}")')
for _ in range(2): st2(f'press("{bid}", "ArrowUp")')  # month=2
print("  after 2x ArrowUp:",vals(obs))
env.close()

# --- Method C: clear then fill ---
print("=== C: clear + fill full date ===")
env,obs=fresh()
g=obs.get("goal","");m=re.search(r'(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})',g)
val=m.group(1)
els=T._extract_bg_elements(obs,max_elements=48)
bid=next((e["bid"] for e in els if e.get("role")=="spinbutton"),None)
def st3(a):
    global obs
    try: obs,r,t,_,_=env.step(a);return r,t
    except Exception as e: print("  ERR",str(e)[:40]);return 0,0
st3(f'clear("{bid}")')
st3(f'fill("{bid}", "{val}")')
print("  after clear+fill:",vals(obs))
env.close()
