"""Dump datepicker header (current month/year) + nav controls.
Run: docker cp dp_dump2.py ppo_v25e:/tmp/ && docker exec ppo_v25e python3 /tmp/dp_dump2.py
"""
import gymnasium as gym
import browsergym.miniwob  # noqa

env = gym.make("browsergym/miniwob.choose-date", headless=True)
obs, _ = env.reset(seed=10)
print("GOAL:", obs.get("goal", ""))
tb = None
for n in obs["axtree_object"]["nodes"]:
    if not n.get("ignored") and n.get("role", {}).get("value", "") == "textbox":
        tb = n.get("browsergym_id"); break
obs, _, _, _, _ = env.step(f'click("{tb}")')
print("=== ALL non-ignored nodes after opening picker (role | name) ===")
for n in obs["axtree_object"]["nodes"]:
    if n.get("ignored"):
        continue
    r = n.get("role", {}).get("value", "")
    nm = n.get("name", {}).get("value", "")
    if nm.strip():  # only named nodes
        bid = n.get("browsergym_id", "")
        print(f"  {r:13s} bid={bid:4} {nm[:35]!r}")
env.close()
