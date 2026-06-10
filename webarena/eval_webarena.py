"""eval_webarena.py
Оценка обученной политики WebAgent-RL+ на WebArena-Lite (165 тест-задач).

Формирует таблицу результатов по сайтам (Reddit, GitLab, CMS, Map, Shopping)
и общий Success Rate — данные для диплома.

Запуск:
  python eval_webarena.py \\
      --checkpoint checkpoints/webarena_full_s1/policy_webarena_full_s1_final.pt \\
      --output outputs/eval_webarena_s1.csv

  # С LLM-планером:
  python eval_webarena.py \\
      --checkpoint checkpoints/webarena_full_s1/policy_webarena_full_s1_final.pt \\
      --use-llm \\
      --model-path /models/Qwen3-8B \\
      --output outputs/eval_webarena_s1_llm.csv

  # Eval только на подмножестве сайтов:
  python eval_webarena.py \\
      --checkpoint ... \\
      --sites shopping,reddit \\
      --output outputs/eval_subset.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

_WEBARENA_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_WEBARENA_DIR)
_WORKSPACE = os.path.dirname(_REPO_ROOT)
if _WORKSPACE not in sys.path:
    sys.path.insert(0, _WORKSPACE)

import numpy as np
import torch
import gymnasium as gym

try:
    import browsergym.webarena  # noqa: F401
    _WEBARENA_AVAILABLE = True
except ImportError:
    _WEBARENA_AVAILABLE = False

from webagent_rl_plus.executor.policy import ExecutorPolicy
from webagent_rl_plus.planner.llm_planner import build_planner
from webagent_rl_plus.reward.reward_fusion import RewardFusion
from webagent_rl_plus.utils.seed import set_global_seed
from webagent_rl_plus.utils.logging import get_logger

from webagent_rl_plus.env.webarena_env import (
    WebArenaAdapter,
    get_eval_task_ids,
    detect_site,
    get_site_urls,
)

logger = get_logger(__name__)


# ── Конфигурация по умолчанию (eval) ─────────────────────────────────────────

DEFAULT_EVAL_CFG = {
    "env": {
        "headless": True,
        "max_steps_per_episode": 30,
        "dom_candidates_k": 64,
        "dom_max_tokens": 1024,
        "step_timeout_s": 30,
        "n_parallel_envs": 1,
    },
    "executor": {
        "hidden_dim": 512,
        "n_action_types": 4,
    },
    "llm": {
        "model_name": "Qwen/Qwen3-8B",
        "dtype": "bfloat16",
        "device_map": "cuda:0",
        "attn_implementation": "eager",
        "max_new_tokens": 256,
        "temperature": 0.2,
        "planner_call_freq": 5,
    },
    "reward": {
        "w_orm": 0.5,
        "w_dom": 0.3,
        "w_waypoint": 0.2,
        "penalty_repeat": -0.05,
        "penalty_timeout": -0.2,
        "waypoint_bonus": 0.1,
        "orm_threshold_partial": 0.4,
        "orm_threshold_full": 0.8,
    },
    "use_reward_fusion": True,
}


# ── Eval runner ───────────────────────────────────────────────────────────────

def evaluate(
    policy: ExecutorPolicy,
    planner,
    reward_fusion: RewardFusion,
    task_ids: list[str],
    cfg: dict,
    device: torch.device,
    seed: int = 42,
) -> list[dict]:
    """
    Прогоняет политику на списке задач WebArena.

    Returns:
        Список словарей с результатами по каждой задаче:
        {task_id, site, success, n_steps, total_reward, time_s}
    """
    results = []
    timeout_ms = cfg["env"].get("step_timeout_s", 30) * 1000

    for i, task_id in enumerate(task_ids):
        site = detect_site(task_id)
        logger.info(
            f"[{i + 1}/{len(task_ids)}] Eval task {task_id} ({site})..."
        )

        adapter = WebArenaAdapter(
            task_id=task_id,
            headless=cfg["env"].get("headless", True),
            seed=seed + i,
            timeout_ms=timeout_ms,
        )

        t0 = time.time()
        try:
            result = adapter.run_episode(
                policy, planner, reward_fusion, cfg, device,
            )
            elapsed = time.time() - t0

            results.append({
                "task_id": task_id,
                "site": site,
                "success": result["success"],
                "n_steps": result["n_steps"],
                "total_reward": result["total_reward"],
                "time_s": elapsed,
            })

            status = "✓" if result["success"] else "✗"
            logger.info(
                f"  {status} steps={result['n_steps']} "
                f"reward={result['total_reward']:+.3f} "
                f"time={elapsed:.1f}s"
            )

        except Exception as e:
            elapsed = time.time() - t0
            logger.warning(f"  ✗ FAILED: {e} (time={elapsed:.1f}s)")
            results.append({
                "task_id": task_id,
                "site": site,
                "success": False,
                "n_steps": 0,
                "total_reward": 0.0,
                "time_s": elapsed,
            })

    return results


def print_results_table(results: list[dict]) -> None:
    """Печатает таблицу результатов по сайтам (для диплома)."""
    import pandas as pd

    df = pd.DataFrame(results)

    logger.info("=" * 60)
    logger.info("WebArena-Lite Evaluation Results")
    logger.info("=" * 60)

    # По сайтам
    if "site" in df.columns:
        site_stats = df.groupby("site").agg(
            n_tasks=("success", "count"),
            n_success=("success", "sum"),
            sr=("success", "mean"),
            avg_steps=("n_steps", "mean"),
            avg_reward=("total_reward", "mean"),
            avg_time=("time_s", "mean"),
        )
        site_stats["sr"] = site_stats["sr"] * 100

        logger.info("\nSuccess Rate по сайтам:")
        logger.info("-" * 60)
        for site, row in site_stats.iterrows():
            logger.info(
                f"  {site:12s}: {row['sr']:5.1f}% "
                f"({int(row['n_success'])}/{int(row['n_tasks'])} задач, "
                f"avg {row['avg_steps']:.1f} шагов, "
                f"{row['avg_time']:.1f}s/эпизод)"
            )

    # Общий результат
    overall_sr = df["success"].mean() * 100
    total_tasks = len(df)
    total_success = df["success"].sum()
    avg_steps = df["n_steps"].mean()
    avg_time = df["time_s"].mean()
    total_time = df["time_s"].sum()

    logger.info("-" * 60)
    logger.info(
        f"  {'OVERALL':12s}: {overall_sr:5.1f}% "
        f"({int(total_success)}/{total_tasks} задач, "
        f"avg {avg_steps:.1f} шагов)"
    )
    logger.info(f"  Total time: {total_time:.0f}s ({total_time / 60:.1f} min)")
    logger.info("=" * 60)

    # Таблица в формате LaTeX (для диплома)
    logger.info("\nLaTeX table:")
    logger.info("\\begin{tabular}{lccccc}")
    logger.info("\\toprule")
    sites_order = ["reddit", "gitlab", "cms", "map", "shopping"]
    header = " & ".join(s.capitalize() for s in sites_order) + " & Avg SR \\\\"
    logger.info(f"Method & Model & {header}")
    logger.info("\\midrule")

    values = []
    for s in sites_order:
        site_df = df[df["site"] == s]
        if len(site_df) > 0:
            values.append(f"{site_df['success'].mean() * 100:.1f}\\%")
        else:
            values.append("--")
    values.append(f"{overall_sr:.1f}\\%")
    row_str = " & ".join(values)
    logger.info(
        f"WebAgent-RL+ & Qwen3-8B & {row_str} \\\\"
    )
    logger.info("\\bottomrule")
    logger.info("\\end{tabular}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate WebAgent-RL+ on WebArena-Lite (165 test tasks)",
    )
    parser.add_argument(
        "--checkpoint", "-c", type=str, required=True,
        help="Путь к чекпоинту политики (.pt)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="outputs/eval_webarena.csv",
        help="Путь для CSV с результатами",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Seed для воспроизводимости",
    )
    parser.add_argument(
        "--use-llm", action="store_true",
        help="Использовать LLM-планер (Qwen3-8B)",
    )
    parser.add_argument(
        "--model-path", type=str, default="/models/Qwen3-8B",
        help="Путь к модели LLM-планера",
    )
    parser.add_argument(
        "--max-steps", type=int, default=30,
        help="Максимум шагов на эпизод",
    )
    parser.add_argument(
        "--sites", type=str, default=None,
        help="Фильтр по сайтам через запятую (shopping,reddit,...)",
    )
    parser.add_argument(
        "--max-tasks", type=int, default=None,
        help="Максимум задач для оценки (для отладки)",
    )
    parser.add_argument(
        "--eval-start", type=int, default=647,
        help="Начальный индекс eval split (default: 647)",
    )
    parser.add_argument(
        "--headless", action="store_true", default=True,
        help="Запуск браузера без GUI",
    )
    parser.add_argument(
        "--no-headless", dest="headless", action="store_false",
        help="Запуск браузера с GUI (для отладки)",
    )
    args = parser.parse_args()

    set_global_seed(args.seed)

    logger.info("=" * 60)
    logger.info("WebAgent-RL+ | WebArena Evaluation")
    logger.info("=" * 60)

    # ── Устройство ────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Загрузка чекпоинта ────────────────────────────────────────────
    logger.info(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)

    policy = ExecutorPolicy(
        hidden_dim=DEFAULT_EVAL_CFG["executor"]["hidden_dim"],
        n_action_types=DEFAULT_EVAL_CFG["executor"]["n_action_types"],
        encoder_mode="simple",
    ).to(device)

    policy.load_state_dict(ckpt["policy_state_dict"])
    policy.eval()

    logger.info(
        f"Checkpoint loaded: run_name={ckpt.get('run_name', '?')}, "
        f"seed={ckpt.get('seed', '?')}, "
        f"iter={ckpt.get('iteration', '?')}, "
        f"steps={ckpt.get('env_steps', '?')}"
    )

    # ── Планер ────────────────────────────────────────────────────────
    llm_cfg = dict(DEFAULT_EVAL_CFG["llm"])
    llm_cfg["model_name"] = args.model_path
    planner = build_planner(llm_cfg, use_llm=args.use_llm)
    logger.info(f"Planner: {'QwenPlanner' if args.use_llm else 'MockPlanner'}")

    # ── Reward Fusion ─────────────────────────────────────────────────
    reward_fusion = RewardFusion(DEFAULT_EVAL_CFG["reward"], disabled=False)

    # ── Конфигурация eval ─────────────────────────────────────────────
    eval_cfg = dict(DEFAULT_EVAL_CFG)
    eval_cfg["env"]["max_steps_per_episode"] = args.max_steps
    eval_cfg["env"]["headless"] = args.headless

    # ── Список задач ──────────────────────────────────────────────────
    task_ids = get_eval_task_ids(start=args.eval_start)
    logger.info(f"Eval task pool: {len(task_ids)} задач")

    # Фильтр по сайтам
    if args.sites:
        filter_sites = set(s.strip().lower() for s in args.sites.split(","))
        task_ids = [
            tid for tid in task_ids
            if detect_site(tid) in filter_sites
        ]
        logger.info(
            f"Filtered to sites {filter_sites}: {len(task_ids)} задач"
        )

    # Ограничение количества (для отладки)
    if args.max_tasks:
        task_ids = task_ids[:args.max_tasks]
        logger.info(f"Limited to {args.max_tasks} tasks")

    if not task_ids:
        logger.error("Список задач пуст!")
        return

    # ── Проверка WebArena ─────────────────────────────────────────────
    site_urls = get_site_urls()
    for site, url in site_urls.items():
        logger.info(f"WebArena [{site}]: {url}")

    # ── Запуск оценки ─────────────────────────────────────────────────
    logger.info(f"\nStarting evaluation on {len(task_ids)} tasks...")
    t_start = time.time()

    results = evaluate(
        policy=policy,
        planner=planner,
        reward_fusion=reward_fusion,
        task_ids=task_ids,
        cfg=eval_cfg,
        device=device,
        seed=args.seed,
    )

    t_total = time.time() - t_start
    logger.info(f"\nEvaluation completed in {t_total:.0f}s ({t_total / 60:.1f} min)")

    # ── Сохранение CSV ────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "task_id", "site", "success", "n_steps", "total_reward", "time_s",
        ])
        writer.writeheader()
        writer.writerows(results)

    logger.info(f"Results saved to: {args.output}")

    # ── Печать таблицы ────────────────────────────────────────────────
    print_results_table(results)


if __name__ == "__main__":
    main()
