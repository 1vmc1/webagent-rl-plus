"""Universal per-task episode tracer.

Usage (run with main training PAUSED, or on CPU to avoid GPU OOM):
    python3 diag_task.py login-user
    python3 diag_task.py use-spinner --episodes 5
    python3 diag_task.py --cpu enter-date          # force CPU (safe while training runs)
    python3 diag_task.py --all                      # trace a default task list

Prints per step: chosen action_type, element role/name, final bg_action,
and whether the episode succeeded. Read-only on the checkpoint.
"""
import sys, os, glob, argparse
import torch

sys.path.insert(0, "/workspace")

from webagent_rl_plus.executor.policy import ExecutorPolicy
import train_miniwob as T
import gymnasium as gym
import browsergym.miniwob  # noqa

ACTION_NAMES = {0: "CLICK", 1: "TYPE", 2: "SCROLL", 3: "SELECT"}

DEFAULT_TASKS = [
    # Phase 1 EASY
    "click-button", "click-dialog", "focus-text", "enter-text",
    "click-widget", "login-user", "click-button-sequence", "click-link",
    # Phase 2 MEDIUM
    "click-tab", "click-tab-2", "click-checkboxes", "click-color",
    "navigate-tree", "click-option", "focus-text-2", "click-dialog-2",
    "click-collapsible", "use-spinner",
    # Phase 3 HARD
    "click-checkboxes-soft", "enter-text-dynamic", "social-media",
    # EXCLUDED
    "email-inbox", "search-engine", "enter-date", "enter-time",
    "buy-ticket", "book-flight", "choose-date",
]


def load_policy(device):
    import os as _os
    run = _os.environ.get("DIAG_RUN", "v25f")
    ckpts = sorted(glob.glob(f"/workspace/webagent_rl_plus/checkpoints/{run}/*.pt"),
                   key=os.path.getmtime)
    sft = "/workspace/webagent_rl_plus/outputs/sft_v5.pt"
    load_path = ckpts[-1] if ckpts else sft
    print(f"Loading policy from: {load_path}")
    policy = ExecutorPolicy(hidden_dim=256, n_action_types=4,
                            encoder_mode="deberta",
                            encoder_model="microsoft/deberta-v3-small").to(device)
    state = torch.load(load_path, map_location=device)
    # checkpoints are wrapped: {"policy_state_dict":..., "iteration":...}
    if isinstance(state, dict) and "policy_state_dict" in state:
        print(f"  >> checkpoint iteration = {state.get('iteration','?')} "
              f"(penalty_fail active from iter 175+)")
        sd = state["policy_state_dict"]
    else:
        sd = state
    policy.load_state_dict(sd, strict=False)
    policy.eval()
    return policy


def trace_task(task, policy, device, n_ep=3, max_steps=10):
    try:
        env = gym.make(f"browsergym/miniwob.{task}", headless=True)
    except Exception as e:
        print(f"\n##### {task}: cannot create env: {e}")
        return
    n_succ = 0
    for ep in range(n_ep):
        obs, info = env.reset(seed=200 + ep)
        task_desc = obs.get("goal", "")
        goal_fields = T._extract_goal_fields(task_desc)
        print(f"\n===== {task} EP{ep} | goal={task_desc[:70]!r}")
        print(f"      slots={goal_fields.get('_slots')}")
        hidden = policy.init_hidden(device)
        ok = False
        for step in range(max_steps):
            bg_elements = T._extract_bg_elements(obs, max_elements=48)
            dom_texts = [el["text"] for el in bg_elements] or ["[empty page]"]
            with torch.no_grad():
                act_out = policy.act(dom_texts, "Complete the task", hidden,
                                     deterministic=True)
            hidden = act_out["new_hidden"]
            at, ei = act_out["action_type"], act_out["element_idx"]
            el = bg_elements[min(ei, len(bg_elements) - 1)] if bg_elements else {}
            bg_action = T._policy_to_browsergym_action(
                act_out, bg_elements, dom_texts, task_desc, "", goal_fields)
            print(f"  s{step}: {ACTION_NAMES.get(at, at):6s} "
                  f"role={el.get('role','')[:9]:9s} name={el.get('name','')[:12]!r:14s} | {bg_action[:48]}")
            obs, r, term, trunc, info = env.step(bg_action)
            if term or trunc:
                ti = info.get("task_info", {})
                ok = bool(ti.get("DONE_GLOBAL") and ti.get("REWARD_GLOBAL", 0) > 0)
                print(f"  -> success={ok}")
                break
        n_succ += int(ok)
    print(f"  [{task}] {n_succ}/{n_ep} succeeded")
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", help="task names")
    ap.add_argument("--all", action="store_true", help="trace default task list")
    ap.add_argument("--cpu", action="store_true", help="force CPU (safe during training)")
    ap.add_argument("--episodes", type=int, default=3)
    args = ap.parse_args()

    device = torch.device("cpu") if args.cpu else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    policy = load_policy(device)

    tasks = DEFAULT_TASKS if args.all else (args.tasks or ["login-user"])
    for t in tasks:
        trace_task(t, policy, device, n_ep=args.episodes)


if __name__ == "__main__":
    main()
