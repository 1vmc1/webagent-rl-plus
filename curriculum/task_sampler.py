"""webagent_rl_plus/curriculum/task_sampler.py
Адаптивный куррикулум задач: выбирает задачи по неопределённости
оценки критика и ожидаемой обучающей ценности.

Статистика хранится в SQLite.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from webagent_rl_plus.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TaskSpec:
    """Спецификация одной задачи."""
    task_id: str
    description: str
    start_url: str
    predicates: list[dict] = field(default_factory=list)
    waypoints: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "description": self.description,
            "start_url": self.start_url,
            "predicates": self.predicates,
            "waypoints": self.waypoints,
            "metadata": self.metadata,
        }


@dataclass
class EpisodeStats:
    """Статистика одного завершённого эпизода."""
    task_id: str
    success: bool
    n_steps: int
    total_reward: float
    value_variance: float = 0.0    # дисперсия оценок критика за эпизод


class TaskSampler:
    """
    Управляет пулом задач и выбирает следующую задачу для обучения.

    Вес задачи τ:
        w(τ) = α·u(τ) + β·(1 − |p_succ(τ) − 0.5|) + γ·novelty(τ)

    Где:
        u(τ)       — неопределённость (дисперсия value-функции)
        p_succ(τ)  — доля успешных эпизодов
        novelty(τ) — нормированное время с последнего запуска
    """

    def __init__(self, config: dict, task_pool: list[TaskSpec], disable_curriculum: bool = False) -> None:
        self._disable_curriculum = disable_curriculum
        self.alpha = config.get("alpha", 0.4)
        self.beta = config.get("beta", 0.4)
        self.gamma = config.get("gamma", 0.2)
        self.min_psucc = config.get("min_psucc_threshold", 0.05)
        self.max_psucc = config.get("max_psucc_threshold", 0.95)
        self.update_freq = config.get("update_freq", 10)
        self.uncertainty_window = config.get("uncertainty_window", 20)
        self.db_path = Path(config.get("db_path", "curriculum.db"))

        self._tasks: dict[str, TaskSpec] = {t.task_id: t for t in task_pool}
        self._episode_counter = 0

        self._db = self._init_db()
        self._ensure_tasks_registered()

    # ── Публичный API ──────────────────────────────────────────────────────────

    def sample(self, n: int = 1) -> list[TaskSpec]:
        """Выбирает n задач пропорционально весам куррикулума."""
        if self._disable_curriculum:
            active_ids = list(self._tasks.keys())
        else:
            active_ids = self._get_active_task_ids()
            if not active_ids:
                logger.warning("No active tasks — returning random from full pool.")
                active_ids = list(self._tasks.keys())

        weights = np.array([self._compute_weight(tid) for tid in active_ids])
        weights = np.clip(weights, 1e-6, None)
        weights = weights / weights.sum()

        chosen_ids = np.random.choice(active_ids, size=min(n, len(active_ids)),
                                    replace=False, p=weights)
        return [self._tasks[tid] for tid in chosen_ids]

    def update(self, stats: EpisodeStats) -> None:
        """Обновляет статистику задачи после завершения эпизода."""
        self._episode_counter += 1
        self._record_episode(stats)

        if self._episode_counter % self.update_freq == 0:
            self._prune_mastered_tasks()

    def get_stats(self, task_id: str) -> dict:
        """Возвращает агрегированную статистику задачи."""
        cur = self._db.execute(
            """
            SELECT COUNT(*), SUM(success), AVG(n_steps),
                   AVG(value_variance), MAX(timestamp)
            FROM episodes WHERE task_id = ?
            """,
            (task_id,),
        )
        row = cur.fetchone()
        if not row or row[0] == 0:
            return {"n_episodes": 0, "psucc": 0.5, "avg_steps": 0,
                    "uncertainty": 0.5, "last_seen": 0}
        n, n_succ, avg_steps, avg_var, last_seen = row
        return {
            "n_episodes": n,
            "psucc": (n_succ or 0) / n,
            "avg_steps": avg_steps or 0,
            "uncertainty": avg_var or 0.5,
            "last_seen": last_seen or 0,
        }

    def pool_size(self) -> int:
        return len(self._tasks)

    def active_pool_size(self) -> int:
        return len(self._get_active_task_ids())

    # ── Внутренние методы ──────────────────────────────────────────────────────

    def _compute_weight(self, task_id: str) -> float:
        stats = self.get_stats(task_id)
        n_eps = stats["n_episodes"]

        # Exploration bonus: tasks with <5 episodes get high priority
        if n_eps < 5:
            return 2.0  # High weight to ensure all tasks get tried

        # Неопределённость критика
        u = float(stats["uncertainty"])

        # Близость к 50% успешности (информативная сложность)
        psucc = float(stats["psucc"])
        info_gain = 1.0 - abs(psucc - 0.5) * 2  # max при psucc=0.5

        # Новизна: нормированное время с последнего запуска
        last_seen = float(stats["last_seen"])
        now = time.time()
        novelty = min(1.0, (now - last_seen) / 3600) if last_seen > 0 else 1.0

        # Floor weight to prevent starvation
        base_weight = self.alpha * u + self.beta * info_gain + self.gamma * novelty
        return max(base_weight, 0.1)  # minimum weight for any task

    def _get_active_task_ids(self) -> list[str]:
        """Задачи, не вышедшие за пороги min/max psucc."""
        active = []
        for tid in self._tasks:
            stats = self.get_stats(tid)
            psucc = stats["psucc"]
            n = stats["n_episodes"]
            # Активна если:
            # 1. Ещё не пробовали (новая задача)
            # 2. Мало попыток — даём шанс (< 10 эпизодов)
            # 3. psucc в рабочем диапазоне
            if n < 10 or (self.min_psucc <= psucc <= self.max_psucc):
                active.append(tid)
        return active

    def _prune_mastered_tasks(self) -> None:
        mastered = []
        for tid in list(self._tasks.keys()):
            stats = self.get_stats(tid)
            if stats["n_episodes"] >= 5 and stats["psucc"] > self.max_psucc:
                mastered.append(tid)
        if mastered:
            logger.info(f"Curriculum: {len(mastered)} tasks mastered and deactivated.")

    # ── SQLite ─────────────────────────────────────────────────────────────────

    def _init_db(self) -> sqlite3.Connection:
        db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        db.execute("""
            CREATE TABLE IF NOT EXISTS episodes (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id       TEXT NOT NULL,
                success       INTEGER NOT NULL,
                n_steps       INTEGER NOT NULL,
                total_reward  REAL NOT NULL,
                value_variance REAL NOT NULL DEFAULT 0.0,
                timestamp     REAL NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                spec    TEXT NOT NULL
            )
        """)
        db.commit()
        return db

    def _ensure_tasks_registered(self) -> None:
        for task in self._tasks.values():
            self._db.execute(
                "INSERT OR IGNORE INTO tasks (task_id, spec) VALUES (?, ?)",
                (task.task_id, json.dumps(task.to_dict())),
            )
        self._db.commit()

    def _record_episode(self, stats: EpisodeStats) -> None:
        self._db.execute(
            """
            INSERT INTO episodes
                (task_id, success, n_steps, total_reward, value_variance, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                stats.task_id,
                int(stats.success),
                stats.n_steps,
                stats.total_reward,
                stats.value_variance,
                time.time(),
            ),
        )
        self._db.commit()
