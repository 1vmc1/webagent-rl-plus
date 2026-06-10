"""Test: does fill of FULL date string with slashes solve enter-date?"""
import sys
sys.path.insert(0, "/workspace/webagent_rl_plus")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa
import re

for task, pat in [("enter-date", r'(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})'),
                  ("enter-time", r'(\d{1,2}:\d{2}(?:\s*[AP]M)?)')]:
    for seed in range(3):
        env = gym.make(f"browsergym/miniwob.{task}", headless=True)
        obs,_ = env.reset(seed=seed)
        g=obs.get("goal","")
        m=re.search(pat, g, re.I)
        val=m.group(1) if m else "?"
        els=T._extract_bg_elements(obs,max_elements=48)
        sb=next((e for e in els if e.get("role")=="spinbutton" or e.get("editable")),None)
        obs,r,term,_,_=env.step(f'fill("{sb["bid"]}", "{val}")')
        e2=T._extract_bg_elements(obs,max_elements=48)
        sub=next((e for e in e2 if (e.get('name') or '').strip().lower() in ('submit','ok','done','set')),None)
        if not sub:
            sub=next((e for e in e2 if e.get('role')=='button'),None)
        if sub:
            obs,r,term,_,_=env.step(f'click("{sub["bid"]}")')
        print(f"{task} seed{seed}: val={val!r} -> reward={r:.2f} {'SUCCESS' if r>0 else 'fail'}")
        env.close()
