"""Verify datepicker opens and _extract_bg_elements sees nav after click."""
import sys
sys.path.insert(0, "/workspace")
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa

env = gym.make("browsergym/miniwob.choose-date", headless=True)
obs, _ = env.reset(seed=0)
els = T._extract_bg_elements(obs, max_elements=48)
tb = next((e for e in els if e.get("role") == "textbox"), None)
print("textbox bid:", tb["bid"] if tb else None)
# click it
obs, _, _, _, _ = env.step(f'click("{tb["bid"]}")')
els2 = T._extract_bg_elements(obs, max_elements=48)
print(f"after click: {len(els2)} elements extracted")
names = [(e.get("role"), (e.get("name") or "")[:12]) for e in els2]
prev = [n for n in names if "prev" in n[1].lower()]
days = [n for n in names if (n[1].strip().isdigit())]
print("Prev found:", prev)
print("day cells found:", len(days), "first few:", days[:5])
print("month text in dom_texts:", [e["text"][:20] for e in els2 if any(m in e["text"].lower() for m in ["december","january","march","november"])][:3])
env.close()
