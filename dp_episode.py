"""Run a full choose-date episode with datepicker to check for success/loops."""
import sys
sys.path.insert(0, "/workspace")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa

env = gym.make("browsergym/miniwob.choose-date", headless=True)
for ep in range(3):
    obs, _ = env.reset(seed=ep)
    goal = obs.get("goal","")
    # parse slots from goal MM/DD/YYYY
    import re
    m = re.search(r"(\d{2})/(\d{2})/(\d{4})", goal)
    slots = [m.group(1), m.group(2), m.group(3)] if m else []
    gf = {"_slots": slots}
    print(f"\nEP{ep} goal={goal[:40]} slots={slots}")
    for step in range(20):
        els = T._extract_bg_elements(obs, max_elements=48)
        dom_texts=[e["text"] for e in els]
        # let datepicker drive; if it passes, click Submit
        act_out={"action_type":3,"element_idx":0,"new_hidden":None}
        dec = T._datepicker_action(els, dom_texts, gf, act_out)
        if dec is None:
            # datepicker done — press submit
            sub = next((e for e in els if (e.get("name") or "").strip().lower()=="submit"), None)
            dec = f'click("{sub["bid"]}")' if sub else "noop"
        obs, r, term, trunc, info = env.step(dec)
        print(f"  s{step}: {dec[:30]} | reward={r:.2f} term={term}")
        if term:
            print(f"  -> {'SUCCESS' if r>0 else 'FAIL'}")
            break
env.close()
