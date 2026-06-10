"""Year breaks (4 digits). Test: digits packed per field, and per-subfield focus+fill."""
import sys
sys.path.insert(0, "/workspace/webagent_rl_plus")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa
import re

def vals(obs):
    return [(n.get("name",{}).get("value",""), (n.get("value",{}) or {}).get("value") if isinstance(n.get("value"),dict) else None)
            for n in obs["axtree_object"]["nodes"] if n.get("role",{}).get("value","")=="spinbutton"]

def get_bids(obs):
    # raw bids per subfield name (all 14, but try anyway) + check if extract gives sub-bids
    out={}
    for n in obs["axtree_object"]["nodes"]:
        if n.get("role",{}).get("value","")=="spinbutton":
            out[n.get("name",{}).get("value","")]=n.get("browsergym_id")
    return out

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
        except Exception as e: print("   ERR",str(e)[:40]); return 0,False
    if method=="type_string":
        # focus, then press digits of each field with NO break inside a field, ArrowRight between
        st(f'focus("{bid}")')
        st(f'press("{bid}", "{mm}")')   # whole number as one press? try
        st(f'press("{bid}", "ArrowRight")')
        st(f'press("{bid}", "{dd}")')
        st(f'press("{bid}", "ArrowRight")')
        st(f'press("{bid}", "{yy}")')
    elif method=="fill_after_focus":
        # focus each subfield via repeated ArrowRight, fill each
        st(f'focus("{bid}")')
        st(f'fill("{bid}", "{mm}")')
        st(f'press("{bid}", "ArrowRight")')
        st(f'fill("{bid}", "{dd}")')
        st(f'press("{bid}", "ArrowRight")')
        st(f'fill("{bid}", "{yy}")')
    fin=vals(obs)
    els2=T._extract_bg_elements(obs,max_elements=48)
    sub=next((e for e in els2 if (e.get('name') or '').strip().lower()=='submit'),None)
    r=0
    if sub: r,_=st(f'click("{sub["bid"]}")')
    print(f"  {method} seed{seed}: target={mm}/{dd}/{yy} final={fin} -> {'SUCCESS' if r>0 else 'fail'}")

for meth in ["type_string","fill_after_focus"]:
    for s in range(2): run(meth,s)
