"""Find where the month name lives after opening the calendar."""
import sys
sys.path.insert(0, "/workspace")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa

env = gym.make("browsergym/miniwob.choose-date", headless=True)
obs, _ = env.reset(seed=0)
els = T._extract_bg_elements(obs, max_elements=48)
tb = next((e for e in els if e.get("role") == "textbox"), None)
obs, _, _, _, _ = env.step(f'click("{tb["bid"]}")')
els2 = T._extract_bg_elements(obs, max_elements=48)
MONTHS = ["january","february","march","april","may","june","july","august",
          "september","october","november","december"]
print("=== searching month in extracted elements (role/name/text) ===")
for e in els2:
    blob = f"{e.get('role','')} | {e.get('name','')} | {e.get('text','')}".lower()
    if any(m in blob for m in MONTHS):
        print("  FOUND in element:", e.get("role"), repr(e.get("name","")[:20]), repr(e.get("text","")[:40]))
# also check raw axtree for the month node role
print("=== raw axtree nodes containing a month ===")
for n in obs["axtree_object"]["nodes"]:
    nm = n.get("name", {}).get("value", "") if isinstance(n.get("name"), dict) else ""
    if any(m == nm.strip().lower() for m in MONTHS):
        print("  raw node role:", n.get("role",{}).get("value",""), "name:", repr(nm), "bid:", n.get("browsergym_id"))
env.close()
