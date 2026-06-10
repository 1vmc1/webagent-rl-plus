"""train_webarena.py
Запуск обучения WebAgent-RL+ на WebArena через BrowserGym.

Форк train_miniwob.py с адаптацией:
  - Пул задач: 647 WebArena-Lite задач (вместо 28 MiniWob)
  - Среда: browsergym/webarena.{task_id}
  - Увеличенные таймауты и горизонт
  - Интеграция WebArena evaluator в ORM
  - Поддержка DGX01 V100 x8 (multi-seed запуски)

Запуск:
  python train_webarena.py --config-name webarena seed=1 +run_name=webarena_s1
  python train_webarena.py --config-name webarena seed=1 use_llm=true \\
      llm.model_name=/models/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)

import csv
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import multiprocessing as mp

import gymnasium as gym

# WebArena регистрация — должна произойти до gym.make()
try:
    import browsergym.webarena  # noqa: F401
    _WEBARENA_AVAILABLE = True
except ImportError:
    _WEBARENA_AVAILABLE = False

import hydra
from omegaconf import DictConfig, OmegaConf

from webagent_rl_plus.executor.policy import ExecutorPolicy
from webagent_rl_plus.planner.llm_planner import build_planner
from webagent_rl_plus.reward.reward_fusion import RewardFusion
from webagent_rl_plus.curriculum.task_sampler import TaskSampler, TaskSpec, EpisodeStats
from webagent_rl_plus.utils.seed import set_global_seed
from webagent_rl_plus.utils.logging import get_logger

# WebArena-специфичные модули
from webagent_rl_plus.env.webarena_env import (
    WebArenaAdapter,
    build_webarena_task_pool,
    extract_bg_elements,
    policy_to_browsergym_action,
    get_site_urls,
)

logger = get_logger(__name__)


# ── Проверка окружения WebArena ───────────────────────────────────────────────

def _check_webarena_env() -> None:
    """Проверяет что WebArena окружение готово к работе."""
    if not _WEBARENA_AVAILABLE:
        logger.warning(
            "browsergym.webarena не установлен. "
            "Установите: pip install browsergym[webarena]"
        )

    # Проверяем переменные окружения
    site_urls = get_site_urls()
    for site, url in site_urls.items():
        logger.info(f"WebArena [{site}]: {url}")

    # Проверяем доступность хотя бы одного сайта
    import urllib.request
    for site, url in site_urls.items():
        try:
            req = urllib.request.Request(url, method="HEAD")
            urllib.request.urlopen(req, timeout=5)
            logger.info(f"  ✓ {site} доступен")
        except Exception as e:
            logger.warning(f"  ✗ {site} недоступен: {e}")


# ── Параллельный сбор эпизодов ────────────────────────────────────────────────

def _run_episode_worker(args: tuple) -> dict | None:
    """
    Точка входа для дочернего процесса. Импорты внутри — чтобы не тащить
    состояние родителя (CUDA-контекст) в форкнутый процесс.
    """
    task_id, headless, ep_seed, cfg, policy_state_dict = args

    import torch
    import numpy as np
    import gymnasium as gym

    try:
        import browsergym.webarena  # noqa: F401
    except ImportError:
        pass

    from webagent_rl_plus.executor.policy import ExecutorPolicy
    from webagent_rl_plus.planner.llm_planner import build_planner
    from webagent_rl_plus.reward.reward_fusion import RewardFusion
    from webagent_rl_plus.env.webarena_env import WebArenaAdapter
    from webagent_rl_plus.utils.seed import set_global_seed

    set_global_seed(ep_seed)

    # В мультипроцессе — без LLM (GPU не шарится)
    worker_use_llm = (
        cfg.get("use_llm", False)
        if cfg.get("n_parallel_envs", 1) <= 1
        else False
    )

    device = torch.device("cpu")
    policy = ExecutorPolicy(
        hidden_dim=cfg["executor"].get("hidden_dim", 512),
        n_action_types=cfg["executor"].get("n_action_types", 4),
        encoder_mode="simple",
    ).to(device)
    policy.load_state_dict(policy_state_dict)
    policy.eval()

    planner = build_planner(cfg.get("llm", {}), use_llm=worker_use_llm)
    reward_fusion = RewardFusion(
        cfg["reward"],
        disabled=not cfg.get("use_reward_fusion", True),
    )

    timeout_ms = cfg["env"].get("step_timeout_s", 30) * 1000
    adapter = WebArenaAdapter(
        task_id=task_id,
        headless=headless,
        seed=ep_seed,
        timeout_ms=timeout_ms,
    )

    try:
        result = adapter.run_episode(policy, planner, reward_fusion, cfg, device)
        result["task_id"] = task_id
        return result
    except Exception as e:
        return None


def collect_parallel(
    tasks: list[TaskSpec],
    policy,
    planner,
    reward_fusion,
    cfg: dict,
    device,
    base_seed: int,
    n_workers: int = 1,
) -> list[dict]:
    """
    Собирает эпизоды параллельно (или последовательно при n_workers=1).

    При n_workers=1 — запуск напрямую в главном процессе (LLM доступен).
    При n_workers>1 — multiprocessing.Pool с MockPlanner в воркерах.
    """
    timeout_ms = cfg["env"].get("step_timeout_s", 30) * 1000

    # ── n_workers=1: последовательный запуск ──────────────────────────
    if n_workers <= 1:
        results = []
        for i, task in enumerate(tasks):
            adapter = WebArenaAdapter(
                task_id=task.task_id,
                headless=cfg["env"].get("headless", True),
                seed=base_seed + i,
                timeout_ms=timeout_ms,
            )
            try:
                result = adapter.run_episode(
                    policy, planner, reward_fusion, cfg, device,
                )
                result["task_id"] = task.task_id
                results.append(result)
            except Exception as e:
                logger.warning(f"Episode failed [{task.task_id}]: {e}")
        return results

    # ── n_workers>1: дочерние процессы ────────────────────────────────
    headless = cfg["env"].get("headless", True)
    state_dict = {k: v.cpu() for k, v in policy.state_dict().items()}
    worker_args = [
        (task.task_id, headless, base_seed + i, cfg, state_dict)
        for i, task in enumerate(tasks)
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        raw = pool.map(_run_episode_worker, worker_args)
    return [r for r in raw if r is not None]


# ── PPO update ────────────────────────────────────────────────────────────────

def ppo_update(
    policy, optimizer, transitions: list[dict], cfg: dict, device,
) -> dict:
    """
    PPO-Clip обновление на буфере переходов.
    Идентично train_miniwob.py::ppo_update.
    """
    ppo_cfg = cfg["ppo"]
    n_action_types = cfg["executor"].get("n_action_types", 4)

    rewards = [t["reward"] for t in transitions]
    values  = [t["value"]  for t in transitions]
    dones   = [t["done"]   for t in transitions]

    # GAE
    gamma, lam = ppo_cfg["gamma"], ppo_cfg["gae_lambda"]
    returns, advantages = [], []
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_val = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_val * (1 - float(dones[t])) - values[t]
        gae = delta + gamma * lam * (1 - float(dones[t])) * gae
        advantages.insert(0, gae)
        returns.insert(0, gae + values[t])

    adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    ret_t = torch.tensor(returns, dtype=torch.float32, device=device)
    old_lp = torch.tensor(
        [t["log_prob"] for t in transitions], dtype=torch.float32, device=device,
    )
    act_types = torch.tensor(
        [t["action_type"] for t in transitions], dtype=torch.long, device=device,
    )
    act_types = act_types.clamp(0, n_action_types - 1)
    elem_idxs = torch.tensor(
        [t["element_idx"] for t in transitions], dtype=torch.long, device=device,
    )
    elem_idxs = elem_idxs.clamp(0, 63)

    total_pl, total_vl, total_ent = 0.0, 0.0, 0.0
    n_updates = 0
    mb = ppo_cfg["mini_batch_size"]

    policy.train()
    for _ in range(ppo_cfg["ppo_epochs"]):
        idx = torch.randperm(len(transitions))
        for start in range(0, len(transitions), mb):
            batch = idx[start:start + mb]
            if len(batch) < 2:
                continue
            losses = []
            for i in batch:
                i = i.item()
                t = transitions[i]
                n_elems = len(t["dom_texts"])
                safe_elem = elem_idxs[i].clamp(0, max(0, n_elems - 1))

                ev = policy.evaluate_actions(
                    t["dom_texts"], t["subgoal_text"],
                    act_types[i], safe_elem,
                )
                ratio = torch.exp(ev["log_prob"] - old_lp[i])
                a = adv_t[i]
                pl = -torch.min(
                    ratio * a,
                    torch.clamp(
                        ratio,
                        1 - ppo_cfg["clip_epsilon"],
                        1 + ppo_cfg["clip_epsilon"],
                    ) * a,
                )
                vl = nn.functional.mse_loss(
                    ev["value"], ret_t[i],
                ) * ppo_cfg["value_loss_coeff"]
                ent = -ev["entropy"] * ppo_cfg["entropy_coeff"]
                losses.append(pl + vl + ent)
                total_pl += pl.item()
                total_vl += vl.item()
                total_ent += ev["entropy"].item()
                n_updates += 1

            if losses:
                optimizer.zero_grad()
                torch.stack(losses).mean().backward()
                nn.utils.clip_grad_norm_(
                    policy.parameters(), ppo_cfg["max_grad_norm"],
                )
                optimizer.step()

    n = max(1, n_updates)
    return {
        "policy_loss": total_pl / n,
        "value_loss": total_vl / n,
        "entropy": total_ent / n,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

@hydra.main(config_path="config", config_name="webarena", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logger.info("=" * 60)
    logger.info("WebAgent-RL+ | WebArena Training")
    logger.info("=" * 60)

    set_global_seed(cfg.seed)
    config = OmegaConf.to_container(cfg, resolve=True)

    # ── Проверка WebArena окружения ───────────────────────────────────
    _check_webarena_env()

    # ── run_name ──────────────────────────────────────────────────────
    run_name = config.get("run_name", None)
    if run_name is None:
        parts = []
        if not config.get("use_curriculum", True):
            parts.append("no_curr")
        if not config.get("use_reward_fusion", True):
            parts.append("no_rf")
        if not config.get("use_hierarchy", True):
            parts.append("no_hier")
        if not parts:
            parts = ["webarena_full"]
        run_name = "_".join(parts) + f"_s{cfg.seed}"

    logger.info(f"Run name: {run_name} | seed={cfg.seed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Политика ──────────────────────────────────────────────────────
    policy = ExecutorPolicy(
        hidden_dim=config["executor"].get("hidden_dim", 512),
        n_action_types=config["executor"].get("n_action_types", 4),
        encoder_mode="simple",
    ).to("cpu")

    planner = build_planner(config.get("llm", {}), use_llm=bool(cfg.use_llm))
    policy = policy.to(device)
    optimizer = optim.Adam(policy.parameters(), lr=config["ppo"]["learning_rate"])

    # ── Reward Fusion ─────────────────────────────────────────────────
    use_rf = config.get("use_reward_fusion", True)
    reward_fusion = RewardFusion(config["reward"], disabled=not use_rf)

    # ── Пул задач WebArena ────────────────────────────────────────────
    wa_cfg = config["env"].get("webarena", {})
    task_pool = build_webarena_task_pool(max_tasks=wa_cfg.get("train_task_ids_end", 812), allowed_sites={"shopping", "shopping_admin"})

    if not task_pool:
        logger.error("Пул задач пуст. Проверьте browsergym.webarena и контейнеры.")
        return

    logger.info(f"WebArena task pool: {len(task_pool)} задач")

    # ── Куррикулум ────────────────────────────────────────────────────
    use_curriculum = config.get("use_curriculum", True)
    task_sampler = TaskSampler(
        config=config["curriculum"],
        task_pool=task_pool,
        disable_curriculum=not use_curriculum,
    )

    # ── Параметры обучения ────────────────────────────────────────────
    headless     = config["env"].get("headless", True)
    total_steps  = config["ppo"]["total_env_steps"]
    rollout_size = config["ppo"]["rollout_size"]
    log_freq     = config.get("logging", {}).get("log_every_n_iters", 1)
    ckpt_freq    = config["ppo"]["checkpoint_every_n_iters"]
    n_workers    = config["env"].get("n_parallel_envs", 1)

    logger.info(f"Parallel episodes: {n_workers}")
    logger.info(f"Rollout size: {rollout_size} | Total steps: {total_steps}")

    # ── Директории ────────────────────────────────────────────────────
    ckpt_dir = os.path.join(
        config["ppo"].get("checkpoint_dir", "checkpoints"), run_name,
    )
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # ── CSV метрики ───────────────────────────────────────────────────
    metrics_path = os.path.join("outputs", f"{run_name}.csv")
    metrics_file = open(metrics_path, "w", newline="")
    metrics_writer = csv.writer(metrics_file)
    metrics_writer.writerow([
        "iteration", "env_steps", "reward", "success_pct",
        "policy_loss", "value_loss", "entropy", "task", "site",
    ])
    metrics_file.flush()
    logger.info(f"Metrics → {metrics_path}")

    # ── Буфер и счётчики ─────────────────────────────────────────────
    buffer: list[dict]              = []
    env_steps                       = 0
    iteration                       = 0
    episode_rewards: list[float]    = []
    episode_successes: list[float]  = []
    all_task_stats: list[EpisodeStats] = []

    # ── Статистика по сайтам ──────────────────────────────────────────
    site_successes: dict[str, list[float]] = {}

    logger.info(
        f"Training | total_steps={total_steps} | "
        f"rollout={rollout_size} | workers={n_workers}"
    )

    # ════════════════════════════════════════════════════════════════════
    # Основной цикл обучения
    # ════════════════════════════════════════════════════════════════════

    while env_steps < total_steps:

        # ── Сэмплируем задачи и запускаем эпизоды ─────────────────────
        n_sample = max(1, n_workers)
        tasks = task_sampler.sample(n=n_sample)
        results = collect_parallel(
            tasks=tasks,
            policy=policy,
            planner=planner,
            reward_fusion=reward_fusion,
            cfg=config,
            device=device,
            base_seed=cfg.seed + env_steps,
            n_workers=n_workers,
        )

        for result, task in zip(results, tasks):
            buffer.extend(result["transitions"])
            env_steps += result["n_steps"]
            episode_rewards.append(result["total_reward"])
            episode_successes.append(float(result["success"]))

            # Статистика по сайтам
            site = result.get("site", "unknown")
            if site not in site_successes:
                site_successes[site] = []
            site_successes[site].append(float(result["success"]))

            all_task_stats.append(EpisodeStats(
                task_id=task.task_id,
                success=result["success"],
                n_steps=result["n_steps"],
                total_reward=result["total_reward"],
                value_variance=result["value_variance"],
            ))

        # ── Обновляем куррикулум ──────────────────────────────────────
        for stats in all_task_stats:
            task_sampler.update(stats)
        all_task_stats.clear()

        # ── PPO update когда буфер накоплен ───────────────────────────
        if len(buffer) >= rollout_size:
            metrics = ppo_update(
                policy, optimizer, buffer[:rollout_size], config, device,
            )
            buffer = buffer[rollout_size:]
            iteration += 1

            if iteration % log_freq == 0:
                avg_r = np.mean(episode_rewards[-rollout_size:])
                window = max(rollout_size // max(1, n_workers), 1)
                avg_s = np.mean(episode_successes[-window:]) * 100
                last_task = tasks[-1].task_id if tasks else "?"
                last_site = results[-1].get("site", "?") if results else "?"

                # Статистика по сайтам (последние 20 эпизодов)
                site_stats_str = " | ".join(
                    f"{s}={np.mean(v[-20:]) * 100:.0f}%"
                    for s, v in site_successes.items()
                    if v
                )

                logger.info(
                    f"[Iter {iteration:4d}] steps={env_steps:6d} | "
                    f"reward={avg_r:+.3f} | success={avg_s:.1f}% | "
                    f"pl={metrics['policy_loss']:.4f} | "
                    f"vl={metrics['value_loss']:.4f} | "
                    f"ent={metrics['entropy']:.3f} | "
                    f"task={last_task} ({last_site})"
                )
                if site_stats_str:
                    logger.info(f"  Sites: {site_stats_str}")

                metrics_writer.writerow([
                    iteration, env_steps,
                    f"{avg_r:.4f}", f"{avg_s:.2f}",
                    f"{metrics['policy_loss']:.4f}",
                    f"{metrics['value_loss']:.4f}",
                    f"{metrics['entropy']:.4f}",
                    last_task, last_site,
                ])
                metrics_file.flush()

            # ── Чекпоинт ─────────────────────────────────────────────
            if iteration % ckpt_freq == 0:
                path = os.path.join(
                    ckpt_dir, f"policy_iter_{iteration:05d}.pt",
                )
                torch.save({
                    "iteration":            iteration,
                    "env_steps":            env_steps,
                    "run_name":             run_name,
                    "seed":                 cfg.seed,
                    "benchmark":            "webarena",
                    "policy_state_dict":    policy.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                }, path)
                logger.info(f"Checkpoint: {path}")

    # ── Финал ─────────────────────────────────────────────────────────
    final_path = os.path.join(ckpt_dir, f"policy_{run_name}_final.pt")
    torch.save({
        "policy_state_dict": policy.state_dict(),
        "run_name": run_name,
        "seed": cfg.seed,
        "benchmark": "webarena",
    }, final_path)
    metrics_file.close()

    logger.info(f"Done. Final ckpt: {final_path}")
    logger.info(
        f"Final SR (last 50 ep): "
        f"{np.mean(episode_successes[-50:]) * 100:.1f}%"
    )

    # Финальная статистика по сайтам
    for site, v in site_successes.items():
        logger.info(f"  {site}: {np.mean(v) * 100:.1f}% ({len(v)} episodes)")


if __name__ == "__main__":
    main()
