#!/usr/bin/env python3
"""smoke_test.py — запускать ВНУТРИ контейнера.

  docker compose run --rm agent python smoke_test.py
"""

import sys, os

# /workspace/webagent_rl_plus/webarena/smoke_test.py
# Только /workspace в sys.path! НЕ /workspace/webagent_rl_plus
# — иначе папка webarena/ затеняет browsergym'овский модуль webarena
_WEBARENA_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_WEBARENA_DIR)          # /workspace/webagent_rl_plus
_WORKSPACE = os.path.dirname(_REPO_ROOT)              # /workspace
if _WORKSPACE not in sys.path:
    sys.path.insert(0, _WORKSPACE)

OK = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
WARN = "\033[93m⚠\033[0m"

results = []

def check(name, fn, critical=True):
    try:
        r = fn()
        extra = f" — {r}" if r else ""
        print(f"  {OK} {name}{extra}")
        results.append(True)
    except Exception as e:
        sym = FAIL if critical else WARN
        print(f"  {sym} {name}: {e}")
        results.append(not critical)

# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  WebAgent-RL+ | WebArena Smoke Test")
print("=" * 55)

# ── 1. GPU ─────────────────────────────────────────────────
print("\n[1] GPU")
def _gpu():
    import torch
    assert torch.cuda.is_available(), "no CUDA"
    n = torch.cuda.get_device_name(0)
    g = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return f"{n} ({g:.1f} GB)"
check("CUDA", _gpu)

# ── 2. Dependencies ───────────────────────────────────────
print("\n[2] Dependencies")
for n, s in [("torch","import torch"),("gymnasium","import gymnasium"),
             ("hydra","import hydra"),("transformers","import transformers"),
             ("playwright","from playwright.sync_api import sync_playwright"),
             ("pandas","import pandas")]:
    check(n, lambda s=s: (exec(s), None)[-1])

# ── 3. BrowserGym ─────────────────────────────────────────
print("\n[3] BrowserGym")
check("browsergym.core", lambda: (exec("import browsergym.core"), None)[-1])
check("browsergym.webarena", lambda: (exec("import browsergym.webarena"), None)[-1])

def _tasks():
    import browsergym.webarena as wa
    return f"{len(wa.ALL_WEBARENA_TASK_IDS)} tasks"
check("Task registry", _tasks, critical=False)

# ── 4. Package imports ────────────────────────────────────
print("\n[4] webagent_rl_plus package")
for n, s in [
    ("browser_env",   "from webagent_rl_plus.env.browser_env import ACTION_CLICK"),
    ("policy",        "from webagent_rl_plus.executor.policy import ExecutorPolicy"),
    ("llm_planner",   "from webagent_rl_plus.planner.llm_planner import build_planner"),
    ("reward_fusion", "from webagent_rl_plus.reward.reward_fusion import RewardFusion"),
    ("task_sampler",  "from webagent_rl_plus.curriculum.task_sampler import TaskSampler"),
    ("verifier",      "from webagent_rl_plus.env.verifier import VerifyResult"),
    ("webarena_env",  "from webagent_rl_plus.env.webarena_env import WebArenaAdapter"),
]:
    check(n, lambda s=s: (exec(s), None)[-1])

# ── 5. Site connectivity ──────────────────────────────────
print("\n[5] WebArena sites")
import urllib.request
for name in ["SHOPPING", "CMS"]:
    url = os.environ.get(name, "")
    if not url:
        print(f"  {WARN} {name}: not set")
        continue
    def _site(u=url):
        req = urllib.request.Request(u, method="HEAD")
        return f"HTTP {urllib.request.urlopen(req, timeout=10).status}"
    check(f"{name} → {url}", _site, critical=False)

# ── 6. LLM model ─────────────────────────────────────────
print("\n[6] LLM model")
def _model():
    # Ищем любую Qwen модель в /models/
    base = "/models"
    if not os.path.isdir(base):
        raise FileNotFoundError(base)
    dirs = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    if not dirs:
        raise FileNotFoundError("No model dirs in /models/")
    model_dir = os.path.join(base, dirs[0])
    files = os.listdir(model_dir)
    assert "config.json" in files, f"no config.json in {model_dir}"
    return f"{dirs[0]}: {len(files)} files"
check("LLM model at /models/", _model, critical=False)

# ── 7. Policy forward ────────────────────────────────────
print("\n[7] Policy forward pass")
def _policy():
    import torch
    from webagent_rl_plus.executor.policy import ExecutorPolicy
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pol = ExecutorPolicy(hidden_dim=512, n_action_types=4, encoder_mode="simple").to(dev)
    h = pol.init_hidden(dev)
    with torch.no_grad():
        o = pol.act(['[button] "Submit" (bid=1)', '[textbox] "Q" (bid=2)'], "Click submit", h)
    return f"act={o['action_type']}, elem={o['element_idx']}"
check("ExecutorPolicy.act()", _policy)

# ── 8. BrowserGym step ────────────────────────────────────
print("\n[8] BrowserGym env step (~30s)")
def _env():
    import gymnasium as gym
    try:
        import browsergym.webarena as wa
        tid = wa.ALL_WEBARENA_TASK_IDS[0]
    except Exception:
        return "SKIP — no tasks"
    # Task IDs уже содержат "webarena." (например "webarena.0")
    gym_id = f"browsergym/{tid}" if "webarena." in str(tid) else f"browsergym/webarena.{tid}"
    env = gym.make(gym_id, headless=True, timeout=30000)
    try:
        obs, info = env.reset(seed=42)
        from webagent_rl_plus.env.webarena_env import extract_bg_elements
        elems = extract_bg_elements(obs)
        env.step("noop()")
        goal = obs.get("goal", info.get("goal", "?"))
        return f"{len(elems)} elements, goal='{goal[:35]}...'"
    finally:
        env.close()
check("reset → extract → noop", _env, critical=False)

# ── Summary ───────────────────────────────────────────────
print("\n" + "=" * 55)
n_pass = sum(results)
n_total = len(results)
if all(results):
    print(f"{OK} {n_pass}/{n_total} — всё готово!")
    print("\nЗапуск обучения:")
    print("  docker compose up")
    sys.exit(0)
else:
    n_fail = n_total - n_pass
    print(f"{FAIL} {n_fail} critical failures")
    sys.exit(1)
