"""webagent_rl_plus/reward/reward_fusion.py
Схема Reward Fusion: агрегирует ORM, DOM-верификаторы и waypoint-сигналы
в единый градуированный скаляр вознаграждения.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from webagent_rl_plus.env.verifier import VerifyResult
from webagent_rl_plus.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RewardComponents:
    r_orm: float = 0.0
    r_dom: float = 0.0
    r_waypoint: float = 0.0
    penalty: float = 0.0
    total: float = 0.0
    success: bool = False


class RewardFusion:
    """
    Агрегирует три источника сигнала вознаграждения:
      1. ORM-оценщик (outcome reward model)
      2. DOM-верификаторы
      3. Waypoint-детектор (промежуточные подцели)

    r_total = w1*r_ORM + w2*r_DOM + w3*r_sub - penalty
    """

    def __init__(self, config: dict, disabled: bool = False) -> None:
        self._disabled = disabled
        self.w1 = config.get("w_orm", 0.5)
        self.w2 = config.get("w_dom", 0.3)
        self.w3 = config.get("w_waypoint", 0.2)
        self.penalty_repeat = config.get("penalty_repeat", -0.10)  # v25 (#stuck): stronger base
        self.penalty_timeout = config.get("penalty_timeout", -0.2)
        self.penalty_fail = config.get("penalty_fail", -0.15)  # v25 (#1b): terminal-fail floor
        self.waypoint_bonus = config.get("waypoint_bonus", 0.1)
        self.orm_partial = config.get("orm_threshold_partial", 0.4)
        self.orm_full = config.get("orm_threshold_full", 0.8)

        self._completed_waypoints: set[str] = set()

    def reset(self) -> None:
        """Сбрасывает состояние между эпизодами."""
        self._completed_waypoints = set()

    def compute(
        self,
        verify_result: VerifyResult,
        orm_score: float,
        action_text: str,
        action_history: list[str],
        waypoints_achieved: list[str],
        is_timeout: bool,
        is_terminal_fail: bool = False,
    ) -> RewardComponents:
        """
        Вычисляет итоговое вознаграждение для одного шага.

        Args:
            verify_result: Результат DOM-верификации текущего шага.
            orm_score: Оценка ORM-модели [0, 1] (0 если ещё не финальный шаг).
            action_text: Текстовое описание действия (для детекции повторов).
            action_history: История последних действий.
            waypoints_achieved: Подцели, достигнутые на этом шаге.
            is_timeout: True если эпизод прерван по лимиту шагов.

        Returns:
            RewardComponents с полями по каждой компоненте и итоговым total.
        """
        if self._disabled:
            env_reward = verify_result.r_dom
            total = float(max(-1.0, min(1.0, env_reward)))
            return RewardComponents(
                r_orm=0.0,
                r_dom=env_reward,
                r_waypoint=0.0,
                penalty=0.0,
                total=total,
                success=verify_result.success,
            )
        r_dom = verify_result.r_dom * self.w2

        # ORM: градуированная оценка результата
        if orm_score >= self.orm_full:
            r_orm = self.w1 * 1.0
        elif orm_score >= self.orm_partial:
            r_orm = self.w1 * (orm_score - self.orm_partial) / (self.orm_full - self.orm_partial) * 0.5
        else:
            r_orm = 0.0

        # Waypoint: бонус только за новые подцели
        new_waypoints = [w for w in waypoints_achieved if w not in self._completed_waypoints]
        self._completed_waypoints.update(new_waypoints)
        r_waypoint = len(new_waypoints) * self.waypoint_bonus * self.w3

        # Штрафы
        penalty = 0.0
        if is_timeout:
            penalty += self.penalty_timeout
        if self._is_repeat_action_check(action_text, action_history):
            # v25 (#stuck): progressive penalty. The policy was repeating the
            # same action 6-8x because its input barely changes between steps;
            # a flat -0.05 didn't deter it. Scale the penalty with the run
            # length so a long stuck loop becomes increasingly expensive.
            rc = self._repeat_count(action_text, action_history)
            penalty += self.penalty_repeat * max(1, rc - 1)
        # v25 (#1b): terminal-fail penalty. Without it, ending the episode in
        # failure costs ~0, so the policy collapses to "click the submit button
        # immediately" on multi-step tasks (login-user, button-sequence) — a
        # local optimum that ends the episode cheaply. A small negative makes
        # failing strictly worse than making partial progress, restoring the
        # gradient toward actually completing the task. Graduated reward is
        # preserved (partial ORM/DOM/waypoint still scored above this floor).
        if is_terminal_fail and not verify_result.success:
            penalty += self.penalty_fail

        total = r_orm + r_dom + r_waypoint + penalty
        total = float(max(-1.0, min(1.0, total)))  # clamp

        return RewardComponents(
            r_orm=r_orm,
            r_dom=r_dom,
            r_waypoint=r_waypoint,
            penalty=penalty,
            total=total,
            success=verify_result.success,
        )

    # ── Вспомогательные ───────────────────────────────────────────────────────

    @staticmethod
    def _repeat_count(action_text: str, history: list[str], window: int = 6) -> int:
        cnt = 0
        for a in reversed(history[-window:]):
            if a == action_text:
                cnt += 1
            else:
                break
        return cnt

    @classmethod
    def _is_repeat_action_check(cls, action_text: str, history: list[str]) -> bool:
        # v25 (#stuck): trigger at 2 consecutive repeats (was 3) to catch
        # stuck loops earlier.
        return cls._repeat_count(action_text, history) >= 2


class ORMScorer:
    """
    Outcome Reward Model: оценивает качество результата эпизода.

    В режиме USE_LLM=false использует эвристику на основе DOM-верификаторов.
    В режиме USE_LLM=true использует Qwen2.5-7B через промптинг.
    """

    def __init__(self, config: dict, use_llm: bool = False) -> None:
        self.use_llm = use_llm
        self._llm = None

        if use_llm:
            self._load_llm(config)

    def _load_llm(self, config: dict) -> None:
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch

            model_name = config.get("model_name", "Qwen/Qwen2.5-7B-Instruct")
            logger.info(f"Loading ORM LLM: {model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map=config.get("device_map", "cuda:0"),
                attn_implementation=config.get("attn_implementation", "eager"),
            )
            self._model.eval()
            logger.info("ORM LLM loaded.")
        except Exception as e:
            logger.warning(f"ORM LLM load failed: {e}. Falling back to heuristic.")
            self.use_llm = False

    def score(
        self,
        task_desc: str,
        action_log: list[str],
        final_dom: str,
        verify_result: VerifyResult,
    ) -> float:
        """
        Возвращает оценку [0, 1] качества выполнения задачи.
        """
        if verify_result.success:
            return 1.0

        if not self.use_llm:
            return self._heuristic_score(verify_result)

        return self._llm_score(task_desc, action_log, final_dom)

    def _heuristic_score(self, result: VerifyResult) -> float:
        """Эвристика: доля пройденных предикатов."""
        total = len(result.passed) + len(result.failed)
        if total == 0:
            return 0.0
        return len(result.passed) / total

    def _llm_score(
        self,
        task_desc: str,
        action_log: list[str],
        final_dom: str,
    ) -> float:
        """LLM-промпт для оценки результата."""
        import torch

        log_text = "\n".join(action_log[-10:])  # последние 10 шагов
        dom_snippet = final_dom[:500]

        prompt = (
            f"Task: {task_desc}\n\n"
            f"Agent actions (last 10):\n{log_text}\n\n"
            f"Final DOM (excerpt):\n{dom_snippet}\n\n"
            "Rate how well the agent completed the task.\n"
            "Respond with a single float between 0.0 (complete failure) "
            "and 1.0 (complete success). Only output the number."
        )

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=8,
                temperature=0.1,
                do_sample=False,
            )
        text = self._tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

        try:
            score = float(text.split()[0])
            return max(0.0, min(1.0, score))
        except (ValueError, IndexError):
            return 0.0
