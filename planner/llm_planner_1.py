"""webagent_rl_plus/planner/llm_planner.py
High-level LLM-планер: формирует следующую подцель и макроскилл.

Режимы:
  USE_LLM=false → MockPlanner (детерминированные правила, без GPU)
  USE_LLM=true  → QwenPlanner (Qwen2.5-7B-Instruct через HuggingFace)
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from webagent_rl_plus.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PlannerOutput:
    """Выход планера на один вызов."""
    next_subgoal: str           # описание следующей подцели
    skill: str                  # идентификатор макроскилла
    skill_params: dict          # параметры скилла


# ── Базовый класс ──────────────────────────────────────────────────────────────

class BasePlanner:
    def plan(
        self,
        task_desc: str,
        dom_text: str,
        completed_waypoints: list[str],
        action_history: list[str],
    ) -> PlannerOutput:
        raise NotImplementedError


# ── Mock-планер (USE_LLM=false) ────────────────────────────────────────────────

class MockPlanner(BasePlanner):
    SKILL_KEYWORDS = {
        "login": ["sign in", "log in", "username", "password"],
        "search": ["search", "query", "find"],
        "fill_form": ["form", "input", "fill", "enter"],
        "navigate_to": ["go to", "navigate", "open"],
        "click_button": ["click", "button", "submit"],
    }

    def plan(
        self,
        task_desc: str,
        dom_text: str,
        completed_waypoints: list[str],
        action_history: list[str],
    ) -> PlannerOutput:
        task_lower = task_desc.lower()
        dom_lower = dom_text.lower()

        skill = "click_button"
        subgoal = "Interact with the page to complete the task"

        for skill_name, keywords in self.SKILL_KEYWORDS.items():
            if any(kw in task_lower for kw in keywords):
                skill = skill_name
                subgoal = f"Execute: {skill_name}"
                break

        if "password" in dom_lower and "login" not in completed_waypoints:
            skill = "login"
            subgoal = "Fill login credentials and submit"

        return PlannerOutput(
            next_subgoal=subgoal,
            skill=skill,
            skill_params={"task_desc": task_desc},
        )


# ── LLM-планер (USE_LLM=true) ─────────────────────────────────────────────────

class QwenPlanner(BasePlanner):
    # Краткий системный промпт — меньше токенов, меньше шанс петли
    SYSTEM_PROMPT = (
    "You are a web navigation planner. "
    "Do NOT use <think> tags. Do NOT reason or explain. "
    "Output ONLY a single JSON object on one line, nothing else:\n"
    '{"next_subgoal":"<brief subgoal>","skill":"<login|search|fill_form|navigate_to|click_button|scroll|none>","skill_params":{"fill_text":"<text to type if needed, empty string otherwise>"}}'
    )

    def __init__(self, config: dict) -> None:
        self.cfg = config
        self._cache: OrderedDict[str, PlannerOutput] = OrderedDict()
        self._cache_size = config.get("prompt_cache_size", 64)
        self._max_new_tokens = config.get("max_new_tokens", 64)   # 64 достаточно для JSON
        self._model = None
        self._tokenizer = None
        self._closing_brace_id = None  # stop token id для "}"
        self._load_model()

    def _load_model(self) -> None:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

        model_name = self.cfg.get("model_name", "Qwen/Qwen2.5-7B-Instruct")
        attn = self.cfg.get("attn_implementation", "eager")

        logger.info(f"Loading planner LLM: {model_name} (attn={attn}, 4-bit quantization)")

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )

        # Получаем id токена "}" для использования как stop token
        # Модель остановится сразу после генерации закрывающей скобки
        closing_ids = self._tokenizer.encode("}", add_special_tokens=False)
        self._closing_brace_id = closing_ids[-1] if closing_ids else None
        logger.info(f"Stop token '}}' id: {self._closing_brace_id}")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            attn_implementation=attn,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        self._model.eval()
        logger.info("Planner LLM ready. VRAM usage: ~5GB (4-bit NF4)")

    def plan(
        self,
        task_desc: str,
        dom_text: str,
        completed_waypoints: list[str],
        action_history: list[str],
    ) -> PlannerOutput:
        import torch

        cache_key = self._cache_key(task_desc, completed_waypoints)
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]

        user_msg = self._build_user_message(
            task_desc, dom_text, completed_waypoints, action_history
        )

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)

        # Stop tokens: eos + "}" — модель остановится как только закроет JSON
        stop_ids = [self._tokenizer.eos_token_id]
        if self._closing_brace_id is not None:
            stop_ids.append(self._closing_brace_id)

        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,  # 64 по умолчанию
                do_sample=False,                       # greedy — детерминированно
                pad_token_id=self._tokenizer.eos_token_id,
                eos_token_id=stop_ids,                 # остановка на } или eos
                repetition_penalty=1.3,                # штраф за повторы
            )

        generated = self._tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        # Добавляем закрывающую скобку если модель остановилась на stop token
        if generated and not generated.rstrip().endswith("}"):
            generated = generated + "}"

        result = self._parse_output(generated)

        self._cache[cache_key] = result
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

        return result

    @staticmethod
    def _build_user_message(
        task_desc: str,
        dom_text: str,
        completed_waypoints: list[str],
        action_history: list[str],
    ) -> str:
        history_str = "\n".join(action_history[-3:]) or "none"  # было 5, теперь 3
        waypoints_str = ", ".join(completed_waypoints) or "none"
        dom_snippet = dom_text[:400]  # было 800 — меньше токенов на вход

        return (
            f"Task: {task_desc}\n"
            f"Waypoints done: {waypoints_str}\n"
            f"Last actions: {history_str}\n"
            f"DOM: {dom_snippet}"
        )

    @staticmethod
    def _parse_output(text: str) -> PlannerOutput:
        import re

        # Убираем <think>...</think> блоки если есть (Qwen3)
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
        text = re.sub(r'<think>.*', '', text, flags=re.DOTALL).strip()

        # Убираем markdown если есть
        text = text.strip().removeprefix("```json").removesuffix("```").strip()

        # Ищем самый внешний JSON: от первой { до последней }
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end > start:
            raw = text[start:end+1]
        else:
            raw = text

        # Убираем trailing commas
        raw = re.sub(r',\s*([}\]])', r'\1', raw)

        # Убираем экранированные кавычки внутри JSON
        raw = raw.replace('\\"', '"')

        # Пробуем починить двойные кавычки
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: берём только верхний уровень без вложенных объектов
            match = re.search(r'"next_subgoal"\s*:\s*"([^"]*)"', raw)
            if match:
                return PlannerOutput(
                    next_subgoal=match.group(1)[:100],
                    skill="click_button",
                    skill_params={},
                )
            logger.warning(f"Planner JSON parse failed: {text[:200]}")
            return PlannerOutput(
                next_subgoal="interact with page",
                skill="click_button",
                skill_params={},
            )

        return PlannerOutput(
            next_subgoal=str(data.get("next_subgoal", "interact with page"))[:100],
            skill=data.get("skill", "click_button"),
            skill_params=data.get("skill_params", {}),
        )

    @staticmethod
    def _cache_key(task_desc: str, completed_waypoints: list[str]) -> str:
        return f"{task_desc}|||{','.join(sorted(completed_waypoints))}"


# ── Фабрика ────────────────────────────────────────────────────────────────────

def build_planner(config: dict, use_llm: bool = False) -> BasePlanner:
    if use_llm:
        logger.info("Building QwenPlanner (USE_LLM=true)")
        return QwenPlanner(config)
    else:
        logger.info("Building MockPlanner (USE_LLM=false)")
        return MockPlanner()