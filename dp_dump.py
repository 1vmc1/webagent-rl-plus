"""Dump the jQuery datepicker structure for choose-date / book-flight.
Run inside container (NO heredoc — copy this file in, then run):
    docker cp dp_dump.py ppo_v25e:/tmp/dp_dump.py
    docker exec ppo_v25e python3 /tmp/dp_dump.py
Clicks the date textbox to open the picker, then lists clickable day cells
and navigation controls so we can design the datepicker strategy precisely.
"""
import gymnasium as gym
import browsergym.miniwob  # noqa


def dump(task):
    env = gym.make(f"browsergym/miniwob.{task}", headless=True)
    obs, _ = env.reset(seed=0)
    print("=" * 55, task)
    print("GOAL:", obs.get("goal", ""))
    # find first date-ish textbox
    tb = None
    for n in obs["axtree_object"]["nodes"]:
        if n.get("ignored"):
            continue
        if n.get("role", {}).get("value", "") == "textbox":
            tb = n.get("browsergym_id")
            break
    print("textbox bid:", tb)
    if tb:
        try:
            obs, _, _, _, _ = env.step(f'click("{tb}")')
        except Exception as e:
            print("click failed:", e)
            env.close()
            return
        print("--- after click: clickable elements in DOM ---")
        seen = 0
        for n in obs["axtree_object"]["nodes"]:
            if n.get("ignored"):
                continue
            r = n.get("role", {}).get("value", "")
            nm = n.get("name", {}).get("value", "")
            if r in ("gridcell", "cell", "link", "button", "rowheader",
                     "columnheader", "combobox", "option", "spinbutton"):
                bid = n.get("browsergym_id", "")
                print(f"  {r:12s} bid={bid:4} {nm[:28]!r}")
                seen += 1
        if seen == 0:
            print("  (no calendar elements — picker may need different trigger)")
    env.close()


for t in ["choose-date", "book-flight"]:
    try:
        dump(t)
    except Exception as e:
        print(t, "ERR", e)
