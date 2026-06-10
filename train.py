"""train.py
Точка входа для запуска обучения WebAgent-RL+.

Использование:
    # Базовый запуск (без LLM):
    python train.py

    # С LLM-планером (Qwen2.5-7B):
    python train.py use_llm=true

    # С кастомными параметрами:
    python train.py ppo.learning_rate=1e-4 env.n_parallel_envs=2

    # Headful браузер для дебага:
    python train.py env.headless=false env.n_parallel_envs=1
"""

from __future__ import annotations

import sys

# Windows multiprocessing guard (ОБЯЗАТЕЛЕН для spawn-режима)
if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)

import hydra
from omegaconf import DictConfig, OmegaConf

from webagent_rl_plus.curriculum.task_sampler import TaskSampler, TaskSpec
from webagent_rl_plus.trainer.ppo_trainer import PPOTrainer
from webagent_rl_plus.utils.logging import get_logger
from webagent_rl_plus.utils.seed import set_global_seed

logger = get_logger(__name__)


def build_miniwob_task_pool() -> list[TaskSpec]:
    """
    Строит начальный пул задач из MiniWob++.
    В реальной реализации загружается из BrowserGym.
    Здесь — демонстрационный набор для быстрого старта.
    """
    tasks = []

    # ── Простые задачи (клик по кнопке) ──────────────────────────────────────
    for i in range(10):
        tasks.append(TaskSpec(
            task_id=f"click-button-{i}",
            description="Click the button labeled 'Submit'",
            start_url="about:blank",
            predicates=[
                {"type": "text_present", "value": "submitted", "weight": 1.0, "is_success": True}
            ],
            waypoints=["button_found", "button_clicked"],
        ))

    # ── Задачи с вводом текста ─────────────────────────────────────────────────
    for i in range(10):
        tasks.append(TaskSpec(
            task_id=f"enter-text-{i}",
            description="Enter the text 'Hello World' in the input field and submit",
            start_url="about:blank",
            predicates=[
                {"type": "text_present", "value": "Hello World", "weight": 0.5, "is_success": False},
                {"type": "text_present", "value": "success", "weight": 1.0, "is_success": True},
            ],
            waypoints=["input_found", "text_entered", "submitted"],
        ))

    # ── Навигационные задачи ───────────────────────────────────────────────────
    for i in range(5):
        tasks.append(TaskSpec(
            task_id=f"navigate-{i}",
            description="Click the 'About' link to navigate to the about page",
            start_url="about:blank",
            predicates=[
                {"type": "url_contains", "value": "about", "weight": 1.0, "is_success": True},
            ],
            waypoints=["link_found", "navigated"],
        ))

    return tasks


@hydra.main(config_path="config", config_name="default", version_base="1.3")
def main(cfg: DictConfig) -> None:
    # Печатаем конфиг
    logger.info("=" * 60)
    logger.info("WebAgent-RL+ | Starting training")
    logger.info("=" * 60)
    logger.info(f"\n{OmegaConf.to_yaml(cfg)}")

    # Фиксируем сиды
    set_global_seed(cfg.seed)

    # Строим пул задач
    task_pool = build_miniwob_task_pool()
    logger.info(f"Task pool size: {len(task_pool)}")

    # Инициализируем куррикулум
    task_sampler = TaskSampler(
        config=OmegaConf.to_container(cfg.curriculum, resolve=True),
        task_pool=task_pool,
    )

    # Конвертируем конфиг в dict для трейнера
    config_dict = OmegaConf.to_container(cfg, resolve=True)

    # Запускаем тренер
    trainer = PPOTrainer(
        config=config_dict,
        task_sampler=task_sampler,
        use_llm=bool(cfg.use_llm),
    )

    trainer.train()


if __name__ == "__main__":
    main()
