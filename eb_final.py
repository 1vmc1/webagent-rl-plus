"""Final: full date entry via press. Test both digit-press and ArrowUp,
find which reliably sets all 3 fields and SUCCEEDS."""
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
    mm,dd,yy=int(m.group(1)),int(m.group(2)),int(m.group(3))
    els=T._extract_bg_elements(obs,max_elements=48)
    bid=next((e["bid"] for e in els if e.get("role")=="spinbutton"),None)
    def st(a):
        nonlocal obs
        try: obs,r,t,_,_=env.step(a);return r,t
        except Exception as e: return 0,False
    st(f'focus("{bid}")')
    if method=="digits_tab":
        # type each as digits, Tab between
        for v in [mm,dd,yy]:
            for ch in str(v): st(f'press("{bid}", "{ch}")')
            st(f'press("{bid}", "Tab")')
    elif method=="arrowup":
        # ArrowUp N times per field, ArrowRight to next
        for v in [mm,dd,yy]:
            for _ in range(v): st(f'press("{bid}", "ArrowUp")')
            st(f'press("{bid}", "ArrowRight")')
    fin=vals(obs)
    els2=T._extract_bg_elements(obs,max_elements=48)
    sub=next((e for e in els2 if (e.get('name') or '').strip().lower()=='submit'),None)
    r=0;t=False
    if sub: r,t=st(f'click("{sub["bid"]}")')
    print(f"  {method} seed{seed}: target={mm}/{dd}/{yy} final={fin} -> reward={r:.2f} {'SUCCESS' if r>0 else 'fail'}")

for meth in ["digits_tab","arrowup"]:
    for s in range(2):
        run(meth,s)
