"""Find how to move between Month/Day/Year subfields. Test separators & ArrowRight."""
import sys
sys.path.insert(0, "/workspace/webagent_rl_plus")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa
import re

def vals(obs):
    return [(n.get("name",{}).get("value",""), (n.get("value",{}) or {}).get("value") if isinstance(n.get("value"),dict) else None)
            for n in obs["axtree_object"]["nodes"] if n.get("role",{}).get("value","")=="spinbutton"]

def run(method, seed=0):
    env=gym.make("browsergym/miniwob.enter-date",headless=True)
    obs,_=env.reset(seed=seed)
    g=obs.get("goal","");m=re.search(r'(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})',g)
    mm,dd,yy=m.group(1),m.group(2),m.group(3)
    els=T._extract_bg_elements(obs,max_elements=48)
    bid=next((e["bid"] for e in els if e.get("role")=="spinbutton"),None)
    def st(a):
        nonlocal obs
        try: obs,r,t,_,_=env.step(a);return r,t
        except: return 0,False
    st(f'focus("{bid}")')
    if method=="slash":
        # type with slash separators in one fill-like press sequence
        seq = f"{mm}/{dd}/{yy}"
        for ch in seq:
            k = "/" if ch=="/" else ch
            st(f'press("{bid}", "{k}")')
    elif method=="arrowright":
        for v in [mm,dd,yy]:
            for ch in v: st(f'press("{bid}", "{ch}")')
            st(f'press("{bid}", "ArrowRight")')
    fin=vals(obs)
    els2=T._extract_bg_elements(obs,max_elements=48)
    sub=next((e for e in els2 if (e.get('name') or '').strip().lower()=='submit'),None)
    r=0
    if sub: r,_=st(f'click("{sub["bid"]}")')
    print(f"  {method} seed{seed}: target={mm}/{dd}/{yy} final={fin} -> {'SUCCESS' if r>0 else 'fail'}")

for meth in ["slash","arrowright"]:
    for s in range(2):
        run(meth,s)
