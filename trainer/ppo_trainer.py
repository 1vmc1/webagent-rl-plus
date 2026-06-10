"""webagent_rl_plus/trainer/ppo_trainer.py
Основной цикл обучения PPO для WebAgent-RL+.

Оркестрирует:
  - Сбор траекторий (rollout) через BrowserEnv
  - Вычисление вознаграждений через RewardFusion
  - Обновление политики (PPO-Clip + GAE)
  - Обновление куррикулума
  - Логирование (wandb / console)
  - Сохранение чекпоинтов
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn

from webagent_rl_plus.curriculum.task_sampler import EpisodeStats, TaskSampler, TaskSpec
from webagent_rl_plus.env.browser_env import BrowserEnv, BrowserAction
from webagent_rl_plus.executor.policy import ExecutorPolicy
from webagent_rl_plus.planner.llm_planner import BasePlanner, build_planner
from webagent_rl_plus.reward.reward_fusion import RewardFusion, ORMScorer
from webagent_rl_plus.env.waypoint_detector import WaypointDetector
from webagent_rl_plus.utils.logging import get_logger
from webagent_rl_plus.utils.seed import set_global_seed

logger = get_logger(__name__)


@dataclass
class Transition:
    """Один переход среды для буфера PPO."""
    dom_texts: list[str]
    subgoal_text: str
    action_type: int
    element_idx: int
    log_prob: float
    value: float
    reward: float
    done: bool
    hidden: torch.Tensor


@dataclass
class RolloutBuffer:
    transitions: list[Transition] = field(default_factory=list)

    def add(self, t: Transition) -> None:
        self.transitions.append(t)

    def clear(self) -> None:
        self.transitions.clear()

    def __len__(self) -> int:
        return len(self.transitions)


class PPOTrainer:
    """
    Тренер PPO для WebAgent-RL+.

    Алгоритм:
      1. Для каждой итерации:
         a. Куррикулум выбирает batch_tasks задач
         b. Для каждой задачи запускается эпизод → траектория в буфер
         c. После rollout_size шагов: ppo_epochs итераций обновления политики
         d. Логирование → куррикулум update
      2. Каждые checkpoint_every_n_iters → сохранение весов
    """

    def __init__(
        self,
        config: dict,
        task_sampler: TaskSampler,
        use_llm: bool = False,
    ) -> None:
        self.cfg = config
        self.ppo_cfg = config["ppo"]
        self.env_cfg = config["env"]
        self.reward_cfg = config["reward"]
        self.use_llm = use_llm

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Training device: {self.device}")

        # Политика исполнителя
        self.policy = ExecutorPolicy(
            dom_embed_dim=config["executor"].get("dom_embed_dim", 256),
            hidden_dim=config["executor"].get("hidden_dim", 512),
            n_action_types=config["executor"].get("n_action_types", 4),
            encoder_mode="simple",  # "deberta" требует HuggingFace
        ).to(self.device)

        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=self.ppo_cfg["learning_rate"],
        )

        # Планер
        self.planner: BasePlanner = build_planner(config.get("llm", {}), use_llm=use_llm)

        # Модули вознаграждения
        self.reward_fusion = RewardFusion(self.reward_cfg)
        self.orm = ORMScorer(config.get("llm", {}), use_llm=use_llm)

        # Куррикулум
        self.task_sampler = task_sampler

        # Логирование
        self._use_wandb = config.get("logging", {}).get("use_wandb", False)
        if self._use_wandb:
            self._init_wandb(config)

        # Статистика
        self._total_steps = 0
        self._iteration = 0

        # Checkpoint dir
        self._ckpt_dir = Path(self.ppo_cfg.get("checkpoint_dir", "checkpoints"))
        self._ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Основной метод ─────────────────────────────────────────────────────────

    def train(self) -> None:
        """Запускает полный цикл обучения."""
        total_steps = self.ppo_cfg["total_env_steps"]
        rollout_size = self.ppo_cfg["rollout_size"]
        ckpt_freq = self.ppo_cfg["checkpoint_every_n_iters"]
        log_freq = self.cfg.get("logging", {}).get("log_every_n_iters", 10)
        eval_freq = self.cfg.get("logging", {}).get("eval_every_n_iters", 50)

        buffer = RolloutBuffer()

        logger.info(f"Starting training. Total env steps: {total_steps}")

        with Progress(
            SpinnerColumn(),
            *Progress.get_default_columns(),
            TimeElapsedColumn(),
            transient=True,
        ) as progress:
            task_bar = progress.add_task("Training...", total=total_steps)

            while self._total_steps < total_steps:
                # ── Выбираем задачи из куррикулума ────────────────────────────
                task_specs = self.task_sampler.sample(n=self.env_cfg.get("n_parallel_envs", 1))

                for task_spec in task_specs:
                    ep_steps, ep_reward, ep_success, ep_var = self._run_episode(
                        task_spec, buffer
                    )

                    self._total_steps += ep_steps
                    progress.update(task_bar, advance=ep_steps)

                    # Обновляем куррикулум
                    self.task_sampler.update(EpisodeStats(
                        task_id=task_spec.task_id,
                        success=ep_success,
                        n_steps=ep_steps,
                        total_reward=ep_reward,
                        value_variance=ep_var,
                    ))

                # ── PPO-обновление при накоплении достаточного буфера ─────────
                if len(buffer) >= rollout_size:
                    metrics = self._ppo_update(buffer)
                    buffer.clear()
                    self._iteration += 1

                    if self._iteration % log_freq == 0:
                        self._log(metrics)

                    if self._iteration % eval_freq == 0:
                        self._evaluate()

                    if self._iteration % ckpt_freq == 0:
                        self._save_checkpoint()

        logger.info("Training complete.")
        self._save_checkpoint(final=True)

    # ── Сбор эпизода ──────────────────────────────────────────────────────────

    def _run_episode(
        self,
        task_spec: TaskSpec,
        buffer: RolloutBuffer,
    ) -> tuple[int, float, bool, float]:
        """
        Запускает один эпизод в браузерной среде.

        Returns: (n_steps, total_reward, success, value_variance)
        """
        env = BrowserEnv(self.env_cfg, task_spec.to_dict())
        self.reward_fusion.reset()

        # ── Детектор промежуточных подцелей ───────────────────────────────────
        waypoint_detector = WaypointDetector.from_task_spec(task_spec.to_dict())
        waypoint_detector.reset()

        obs, info = env.reset()
        hidden = self.policy.init_hidden(self.device)

        completed_waypoints: list[str] = []
        action_history: list[str] = []
        total_reward = 0.0
        values: list[float] = []
        n_steps = 0
        success = False

        for step in range(self.env_cfg.get("max_steps_per_episode", 30)):
            dom_texts = [el.to_text() for el in obs.get("elements", [])] or ["[empty]"]

            # ── Планер: каждые planner_call_freq шагов ────────────────────────
            planner_freq = self.cfg.get("llm", {}).get("planner_call_freq", 5)
            if step % planner_freq == 0:
                plan = self.planner.plan(
                    task_desc=obs.get("task_desc", ""),
                    dom_text=obs.get("dom_text", ""),
                    completed_waypoints=completed_waypoints,
                    action_history=action_history,
                )
                current_subgoal = plan.next_subgoal
            # else: используем прежний current_subgoal

            # ── Исполнитель: семплируем действие ──────────────────────────────
            self.policy.eval()
            with torch.no_grad():
                act_out = self.policy.act(dom_texts, current_subgoal, hidden)

            action = np.array([act_out["action_type"], act_out["element_idx"]])
            hidden = act_out["new_hidden"]
            values.append(act_out["value"].item())

            # ── Шаг среды ─────────────────────────────────────────────────────
            next_obs, _, done, truncated, step_info = env.step(action)
            action_history.append(step_info.get("action_text", ""))

            # ── Reward Fusion ──────────────────────────────────────────────────
            verify_result = step_info["verify"]
            is_timeout = truncated and not done

            # ── Waypoint detection ─────────────────────────────────────────────
            html        = next_obs.get("dom_text", "")
            task_params = {"current_url": env.current_url}
            achieved    = waypoint_detector.step(html, task_params)
            completed_waypoints.extend(achieved)
            if achieved:
                logger.info(
                    f"Step {step}: waypoints {achieved} "
                    f"({waypoint_detector.completion_rate():.0%} done)"
                )

            # ORM только на финальном шаге
            orm_score = 0.0
            if done or truncated:
                orm_score = self.orm.score(
                    task_desc=obs.get("task_desc", ""),
                    action_log=action_history,
                    final_dom=next_obs.get("dom_text", ""),
                    verify_result=verify_result,
                )

            reward_comp = self.reward_fusion.compute(
                verify_result=verify_result,
                orm_score=orm_score,
                action_text=action_history[-1] if action_history else "",
                action_history=action_history,
                waypoints_achieved=achieved,       # детектор заполняет список
                is_timeout=is_timeout,
            )

            total_reward += reward_comp.total
            n_steps += 1

            # ── Сохраняем переход в буфер ──────────────────────────────────────
            buffer.add(Transition(
                dom_texts=dom_texts,
                subgoal_text=current_subgoal,
                action_type=act_out["action_type"],
                element_idx=act_out["element_idx"],
                log_prob=act_out["log_prob"].item(),
                value=act_out["value"].item(),
                reward=reward_comp.total,
                done=done or truncated,
                hidden=hidden.detach().cpu(),
            ))

            obs = next_obs
            if done or truncated:
                success = verify_result.success
                break

        env.close()

        value_var = float(np.var(values)) if values else 0.0
        return n_steps, total_reward, success, value_var

    # ── PPO-обновление ─────────────────────────────────────────────────────────

    def _ppo_update(self, buffer: RolloutBuffer) -> dict:
        """Выполняет ppo_epochs итераций обновления на собранном буфере."""
        cfg = self.ppo_cfg
        transitions = buffer.transitions

        # Вычисляем returns и advantages (GAE)
        rewards = [t.reward for t in transitions]
        values = [t.value for t in transitions]
        dones = [t.done for t in transitions]
        returns, advantages = self._compute_gae(rewards, values, dones)

        # Нормируем advantages
        adv_t = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        ret_t = torch.tensor(returns, dtype=torch.float32, device=self.device)
        old_log_probs = torch.tensor(
            [t.log_prob for t in transitions], dtype=torch.float32, device=self.device
        )
        action_types = torch.tensor(
            [t.action_type for t in transitions], dtype=torch.long, device=self.device
        )
        element_idxs = torch.tensor(
            [t.element_idx for t in transitions], dtype=torch.long, device=self.device
        )

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        mini_batch_size = cfg["mini_batch_size"]
        n = len(transitions)

        self.policy.train()

        for epoch in range(cfg["ppo_epochs"]):
            indices = torch.randperm(n)

            for start in range(0, n, mini_batch_size):
                idx = indices[start: start + mini_batch_size]
                if len(idx) < 2:
                    continue

                # Для простоты — усредняем DOM по батчу
                # В полной версии используется batched forward
                batch_losses = []
                for i in idx:
                    t = transitions[i.item()]
                    eval_out = self.policy.evaluate_actions(
                        dom_texts=t.dom_texts[:32],   # ограничиваем для скорости
                        subgoal_text=t.subgoal_text,
                        action_type=action_types[i],
                        element_idx=element_idxs[i],
                    )
                    ratio = torch.exp(eval_out["log_prob"] - old_log_probs[i])
                    adv_i = adv_t[i]

                    # PPO-Clip
                    obj1 = ratio * adv_i
                    obj2 = torch.clamp(ratio, 1 - cfg["clip_epsilon"], 1 + cfg["clip_epsilon"]) * adv_i
                    policy_loss = -torch.min(obj1, obj2)

                    # Value loss
                    value_loss = F.mse_loss(eval_out["value"], ret_t[i]) * cfg["value_loss_coeff"]

                    # Entropy bonus
                    entropy_bonus = -eval_out["entropy"] * cfg["entropy_coeff"]

                    loss = policy_loss + value_loss + entropy_bonus
                    batch_losses.append(loss)

                    total_policy_loss += policy_loss.item()
                    total_value_loss += value_loss.item()
                    total_entropy += eval_out["entropy"].item()

                if batch_losses:
                    total_loss = torch.stack(batch_losses).mean()
                    self.optimizer.zero_grad()
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), cfg["max_grad_norm"])
                    self.optimizer.step()

        n_updates = max(1, cfg["ppo_epochs"] * (n // mini_batch_size))
        return {
            "policy_loss": total_policy_loss / n_updates,
            "value_loss": total_value_loss / n_updates,
            "entropy": total_entropy / n_updates,
            "buffer_size": n,
        }

    def _compute_gae(
        self,
        rewards: list[float],
        values: list[float],
        dones: list[bool],
    ) -> tuple[list[float], list[float]]:
        """Generalized Advantage Estimation."""
        gamma = self.ppo_cfg["gamma"]
        lam = self.ppo_cfg["gae_lambda"]

        n = len(rewards)
        returns = [0.0] * n
        advantages = [0.0] * n
        gae = 0.0

        for t in reversed(range(n)):
            next_val = values[t + 1] if t + 1 < n else 0.0
            delta = rewards[t] + gamma * next_val * (1 - float(dones[t])) - values[t]
            gae = delta + gamma * lam * (1 - float(dones[t])) * gae
            advantages[t] = gae
            returns[t] = gae + values[t]

        return returns, advantages

    # ── Eval, logging, checkpoint ──────────────────────────────────────────────

    def _evaluate(self) -> None:
        """Запускает eval на заморожённом подмножестве задач."""
        logger.info(f"[Eval] Iteration {self._iteration}, steps {self._total_steps}")
        # TODO: запустить на eval_tasks и залогировать success_rate

    def _log(self, metrics: dict) -> None:
        msg = (
            f"[Iter {self._iteration}] "
            f"steps={self._total_steps} "
            f"policy_loss={metrics['policy_loss']:.4f} "
            f"value_loss={metrics['value_loss']:.4f} "
            f"entropy={metrics['entropy']:.4f} "
            f"buf={metrics['buffer_size']}"
        )
        logger.info(msg)

        if self._use_wandb:
            import wandb
            wandb.log({**metrics, "total_steps": self._total_steps}, step=self._iteration)

    def _save_checkpoint(self, final: bool = False) -> None:
        tag = "final" if final else f"iter_{self._iteration:05d}"
        path = self._ckpt_dir / f"policy_{tag}.pt"
        torch.save({
            "iteration": self._iteration,
            "total_steps": self._total_steps,
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)
        logger.info(f"Checkpoint saved: {path}")

    def _init_wandb(self, config: dict) -> None:
        import wandb
        log_cfg = config.get("logging", {})
        wandb.init(
            project=log_cfg.get("wandb_project", "webagent_rl_plus"),
            entity=log_cfg.get("wandb_entity"),
            config=config,
        )


import torch.nn.functional as F
