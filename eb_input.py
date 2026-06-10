"""Find an input mechanism that works for shared-bid date spinbuttons.
Try: keyboard type after focus, select_option, and per-subelement fill.
"""
import sys
sys.path.insert(0, "/workspace/webagent_rl_plus")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa
import re

def try_method(method_name, action_fn):
    env = gym.make("browsergym/miniwob.enter-date", headless=True)
    obs,_ = env.reset(seed=0)
    g=obs.get("goal","")
    m=re.search(r"(\d{2})/(\d{2})/(\d{4})", g)
    mm,dd,yy=m.group(1),m.group(2),m.group(3)
    try:
        r,term = action_fn(env, obs, mm, dd, yy)
        print(f"  {method_name}: reward={r:.2f} term={term} -> {'SUCCESS' if r>0 else 'fail'}")
    except Exception as e:
        print(f"  {method_name}: ERROR {type(e).__name__}: {str(e)[:60]}")
    env.close()

# Method 1: focus bid then keyboard type each value with Tab between
def m_keyboard(env, obs, mm, dd, yy):
    els=T._extract_bg_elements(obs,max_elements=48)
    sb=next((e for e in els if e.get("role")=="spinbutton"),None)
    bid=sb["bid"]
    # click to focus, then type month, tab, day, tab, year
    env.step(f'click("{bid}")')
    for val in [mm,dd,yy]:
        env.step(f'keyboard_type("{val}")')
        env.step('keyboard_press("Tab")')
    els2=T._extract_bg_elements(obs,max_elements=48)
    obs2=env.unwrapped._get_obs() if hasattr(env.unwrapped,'_get_obs') else None
    # submit
    e2=T._extract_bg_elements(env.unwrapped.last_obs if hasattr(env.unwrapped,'last_obs') else obs,max_elements=48)
    sub=next((e for e in e2 if (e.get('name') or '').strip().lower()=='submit'),None)
    o,r,term,_,_=env.step(f'click("{sub["bid"]}")') if sub else (None,0,False,None,None)
    return r,term

# Method 2: fill with Tab-separated (some widgets accept "MM\tDD\tYYYY")
def m_filltab(env, obs, mm, dd, yy):
    els=T._extract_bg_elements(obs,max_elements=48)
    sb=next((e for e in els if e.get("role")=="spinbutton"),None)
    o,r,term,_,_=env.step(f'fill("{sb["bid"]}", "{mm} {dd} {yy}")')
    e2=T._extract_bg_elements(o,max_elements=48)
    sub=next((e for e in e2 if (e.get('name') or '').strip().lower()=='submit'),None)
    o,r,term,_,_=env.step(f'click("{sub["bid"]}")') if sub else (o,r,term,None,None)
    return r,term

try_method("keyboard_type+Tab", m_keyboard)
try_method("fill space-separated", m_filltab)
