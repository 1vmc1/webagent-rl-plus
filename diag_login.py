"""Diagnostic: trace a few login-user episodes to see why SR is ~25%.
Prints per-step: chosen action_type, element role/name, final bg_action.
Run inside container:  python3 /tmp/diag_login.py
Does NOT touch the running training. Loads SFT/latest policy read-only.
"""
import sys, torch
sys.path.insert(0, "/workspace")

from webagent_rl_plus.executor.policy import ExecutorPolicy
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Build policy matching config and load the freshest checkpoint we can find.
import glob, os
ckpts = sorted(glob.glob("/workspace/webagent_rl_plus/checkpoints/v25d/*.pt"),
               key=os.path.getmtime)
sft = "/workspace/webagent_rl_plus/outputs/sft_v5.pt"
load_path = ckpts[-1] if ckpts else sft
print(f"Loading policy from: {load_path}")

policy = ExecutorPolicy(hidden_dim=256, n_action_types=4,
                        encoder_mode="deberta",
                        encoder_model="microsoft/deberta-v3-small").to(DEVICE)
state = torch.load(load_path, map_location=DEVICE)
policy.load_state_dict(state, strict=False)
policy.eval()

ACTION_NAMES = {0: "CLICK", 1: "TYPE", 2: "SCROLL", 3: "SELECT"}

env = gym.make("browsergym/miniwob.login-user", headless=True)
N_EP = 5
for ep in range(N_EP):
    obs, info = env.reset(seed=100 + ep)
    task_desc = obs.get("goal", "")
    goal_fields = T._extract_goal_fields(task_desc)
    print(f"\n===== EP {ep} | goal={task_desc!r}")
    print(f"      slots={goal_fields.get('_slots')}")
    hidden = policy.init_hidden(DEVICE)
    for step in range(8):
        bg_elements = T._extract_bg_elements(obs, max_elements=48)
        dom_texts = [el["text"] for el in bg_elements] or ["[empty page]"]
        with torch.no_grad():
            act_out = policy.act(dom_texts, "Complete the task", hidden, deterministic=True)
        hidden = act_out["new_hidden"]
        at = act_out["action_type"]; ei = act_out["element_idx"]
        el = bg_elements[min(ei, len(bg_elements)-1)] if bg_elements else {}
        bg_action = T._policy_to_browsergym_action(
            act_out, bg_elements, dom_texts, task_desc, "", goal_fields)
        print(f"  step{step}: {ACTION_NAMES.get(at,at):6s} -> "
              f"role={el.get('role',''):10s} name={el.get('name','')!r:14s} | {bg_action}")
        obs, r, term, trunc, info = env.step(bg_action)
        if term or trunc:
            ti = info.get("task_info", {})
            ok = bool(ti.get("DONE_GLOBAL") and ti.get("REWARD_GLOBAL", 0) > 0)
            print(f"  -> done: success={ok}")
            break
env.close()
