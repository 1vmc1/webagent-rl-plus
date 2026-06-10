"""Check if enter-date Month/Day/Year are distinct elements or share a bid."""
import sys
sys.path.insert(0, "/workspace/webagent_rl_plus")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa

for task in ["enter-date", "enter-time"]:
    env = gym.make(f"browsergym/miniwob.{task}", headless=True)
    obs,_ = env.reset(seed=0)
    print(f"\n===== {task} | goal: {obs.get('goal','')[:50]}")
    els = T._extract_bg_elements(obs, max_elements=48)
    print("editable/spinbutton fields:")
    for e in els:
        if e.get("role")=="spinbutton" or e.get("editable") or e.get("role") in ("textbox","input"):
            print(f"  name={e.get('name','')!r:18} bid={e.get('bid'):4} role={e.get('role','')}")
    # also try: fill all 3 fields in order, then submit — does it succeed?
    sb = [e for e in els if e.get("role")=="spinbutton"]
    if task=="enter-date" and len(sb)>=3:
        import re
        m=re.search(r"(\d{2})/(\d{2})/(\d{4})", obs.get("goal",""))
        if m:
            vals={"month":m.group(1),"day":m.group(2),"year":m.group(3)}
            print("  filling all 3 fields by name then submit:")
            for e in sb:
                nm=(e.get("name") or "").strip().lower()
                v=vals.get(nm,"")
                if v:
                    obs,r,term,_,_=env.step(f'fill("{e["bid"]}", "{v}")')
                    print(f"    fill {nm}={v} -> reward={r:.2f}")
            els2=T._extract_bg_elements(obs,max_elements=48)
            sub=next((e for e in els2 if (e.get('name') or '').strip().lower()=='submit'),None)
            if sub:
                obs,r,term,_,_=env.step(f'click("{sub["bid"]}")')
                print(f"    submit -> reward={r:.2f} term={term} {'SUCCESS' if r>0 else 'FAIL'}")
    env.close()
