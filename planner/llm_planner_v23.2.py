"""webagent_rl_plus/planner/llm_planner.py
High-level LLM-планер: формирует следующую подцель и макроскилл.

v3: + Trajectory-as-exemplar (Synapse-style)
    + <think> block stripping for Qwen3
    + fill_text in skill_params

Режимы:
  USE_LLM=false → MockPlanner (детерминированные правила, без GPU)
  USE_LLM=true  → QwenPlanner (Qwen3-8B / Qwen2.5-7B через HuggingFace)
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
    next_subgoal: str
    skill: str
    skill_params: dict


class ExemplarMemory:
    """Stores successful trajectories grouped by task type (Synapse-style)."""

    def __init__(self, max_per_task: int = 5, max_tasks: int = 50):
        self._memory: dict[str, list[list[str]]] = {}
        self._max_per_task = max_per_task
        self._max_tasks = max_tasks

    def add(self, task_desc: str, actions: list[str], success: bool):
        if not success or not actions:
            return
        task_key = self._task_key(task_desc)
        if task_key not in self._memory:
            if len(self._memory) >= self._max_tasks:
                oldest = next(iter(self._memory))
                del self._memory[oldest]
            self._memory[task_key] = []
        compact = [a[:60] for a in actions[:10]]
        if compact not in self._memory[task_key]:
            self._memory[task_key].append(compact)
            if len(self._memory[task_key]) > self._max_per_task:
                self._memory[task_key].pop(0)

    def get_exemplars(self, task_desc: str, n: int = 2) -> list[list[str]]:
        task_key = self._task_key(task_desc)
        return self._memory.get(task_key, [])[:n]

    @staticmethod
    def _task_key(task_desc: str) -> str:
        words = task_desc.lower().split()[:6]
        return " ".join(words)


class BasePlanner:
    def __init__(self):
        self.exemplar_memory = ExemplarMemory()

    def plan(self, task_desc: str, dom_text: str,
             completed_waypoints: list[str], action_history: list[str]) -> PlannerOutput:
        raise NotImplementedError

    def add_exemplar(self, task_desc: str, actions: list[str], success: bool):
        self.exemplar_memory.add(task_desc, actions, success)


class MockPlanner(BasePlanner):
    SKILL_KEYWORDS = {
        "login": ["sign in", "log in", "username", "password"],
        "search": ["search", "query", "find"],
        "fill_form": ["form", "input", "fill", "enter"],
        "navigate_to": ["go to", "navigate", "open"],
        "click_button": ["click", "button", "submit"],
    }

    def plan(self, task_desc: str, dom_text: str,
             completed_waypoints: list[str], action_history: list[str]) -> PlannerOutput:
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
        return PlannerOutput(next_subgoal=subgoal, skill=skill,
                             skill_params={"task_desc": task_desc})


class QwenPlanner(BasePlanner):
    # v5.2: Two prompts — with and without thinking
    SYSTEM_PROMPT_NO_THINK = (
        "You are a web navigation planner. "
        "Do NOT use <think> tags. Do NOT reason or explain. "
        "Output ONLY a single JSON object on one line, nothing else:\n"
        '{"next_subgoal":"<brief subgoal>","skill":"<login|search|fill_form|navigate_to|click_button|scroll|none>","skill_params":{"fill_text":"<text to type if needed, empty string otherwise>"}}'
    )
    SYSTEM_PROMPT_THINK = (
        "You are a web navigation agent. Given a task and DOM state, "
        "decide the next action. You may think step by step.\n"
        "After thinking, output EXACTLY one JSON object:\n"
        '{"next_subgoal":"<brief action>","skill":"<login|search|fill_form|navigate_to|click_button|scroll|none>","skill_params":{"fill_text":"<text to type or empty string>"}}'
    )

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.cfg = config
        self._cache: OrderedDict[str, PlannerOutput] = OrderedDict()
        self._cache_size = config.get("prompt_cache_size", 64)
        self._max_new_tokens = config.get("max_new_tokens", 64)
        self._enable_thinking = config.get("enable_thinking", False)
        self._model = None
        self._tokenizer = None
        self._closing_brace_id = None
        self._load_model()

    def _load_model(self) -> None:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

        model_name = self.cfg.get("model_name", "Qwen/Qwen2.5-7B-Instruct")
        attn = self.cfg.get("attn_implementation", "eager")

        logger.info(f"Loading planner LLM: {model_name} (attn={attn}, 4-bit, "
                     f"thinking={'ON' if self._enable_thinking else 'OFF'})")

        self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=False)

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
        logger.info("Planner LLM ready.")

    def plan(self, task_desc: str, dom_text: str,
             completed_waypoints: list[str], action_history: list[str]) -> PlannerOutput:
        import torch

        cache_key = self._cache_key(task_desc, completed_waypoints)
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]

        user_msg = self._build_user_message(
            task_desc, dom_text, completed_waypoints, action_history,
            self.exemplar_memory,
        )

        # v5.2: Choose prompt based on thinking mode
        system_prompt = self.SYSTEM_PROMPT_THINK if self._enable_thinking else self.SYSTEM_PROMPT_NO_THINK
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]

        # v5.2: apply_chat_template with enable_thinking for Qwen3
        try:
            text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=self._enable_thinking,
            )
        except TypeError:
            # Older tokenizer doesn't support enable_thinking kwarg
            text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)

        # v5.2: KEY FIX — when thinking is ON, do NOT use } as stop token
        # because } appears inside <think> blocks and cuts generation short
        if self._enable_thinking:
            stop_ids = [self._tokenizer.eos_token_id]
            max_tokens = self._max_new_tokens  # should be 256-512
            do_sample = True
            temperature = 0.6
            top_p = 0.9
        else:
            stop_ids = [self._tokenizer.eos_token_id]
            if self._closing_brace_id is not None:
                stop_ids.append(self._closing_brace_id)
            max_tokens = min(self._max_new_tokens, 128)
            do_sample = False
            temperature = 1.0
            top_p = 1.0

        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self._tokenizer.eos_token_id,
                eos_token_id=stop_ids,
                repetition_penalty=1.2,
            )

        generated = self._tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True,
        ).strip()

        if generated and not generated.rstrip().endswith("}"):
            generated = generated + "}"

        result = self._parse_output(generated)

        self._cache[cache_key] = result
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

        return result

    @staticmethod
    def _build_user_message(
        task_desc: str, dom_text: str,
        completed_waypoints: list[str], action_history: list[str],
        exemplar_memory: Optional[ExemplarMemory] = None,
    ) -> str:
        history_str = "\n".join(action_history[-5:]) or "none"
        waypoints_str = ", ".join(completed_waypoints) or "none"
        dom_snippet = dom_text[:600]

        # Trajectory-as-exemplar (Synapse-style)
        exemplar_str = ""
        if exemplar_memory:
            exemplars = exemplar_memory.get_exemplars(task_desc, n=2)
            if exemplars:
                ex_lines = []
                for i, ex in enumerate(exemplars):
                    ex_lines.append(f"Example {i+1}: {' -> '.join(ex[:5])}")
                exemplar_str = "\nPast successes:\n" + "\n".join(ex_lines) + "\n"

        return (
            f"Task: {task_desc}\n"
            f"Waypoints done: {waypoints_str}\n"
            f"Last actions: {history_str}\n"
            f"{exemplar_str}"
            f"DOM: {dom_snippet}"
        )

    @staticmethod
    def _parse_output(text: str) -> PlannerOutput:
        import re
        # v5.2: Strip <think> blocks (Qwen3 thinking mode)
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
        text = re.sub(r'<think>.*', '', text, flags=re.DOTALL).strip()
        # Also strip </think> in case it appears without opening
        text = re.sub(r'</think>', '', text).strip()
        text = text.strip().removeprefix("```json").removesuffix("```").strip()

        # Find the LAST complete JSON object (thinking may produce partial ones)
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end > start:
            raw = text[start:end+1]
        else:
            raw = text

        raw = re.sub(r',\s*([}\]])', r'\1', raw)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # v5.2: Try to find JSON deeper in the text
            for m in re.finditer(r'\{[^{}]*"next_subgoal"[^{}]*\}', text):
                try:
                    data = json.loads(m.group())
                    return PlannerOutput(
                        next_subgoal=str(data.get("next_subgoal", "interact"))[:100],
                        skill=data.get("skill", "click_button"),
                        skill_params=data.get("skill_params", {}),
                    )
                except json.JSONDecodeError:
                    continue

            # Regex fallback
            subgoal_match = re.search(r'"next_subgoal"\s*:\s*"([^"]*)"', raw + text)
            skill_match = re.search(r'"skill"\s*:\s*"([^"]*)"', raw + text)
            fill_match = re.search(r'"fill_text"\s*:\s*"([^"]*)"', raw + text)
            if subgoal_match:
                return PlannerOutput(
                    next_subgoal=subgoal_match.group(1)[:100],
                    skill=skill_match.group(1) if skill_match else "click_button",
                    skill_params={"fill_text": fill_match.group(1) if fill_match else ""},
                )

            # v5.2: Extract intent from raw text (last resort)
            text_lower = text.lower()
            if any(w in text_lower for w in ("click", "press", "tap", "select")):
                # Try to find what to click
                click_target = re.search(r'(?:click|press|tap|select)\s+(?:the\s+)?["\']?(\w+)', text_lower)
                subgoal = f"Click {click_target.group(1)}" if click_target else "Click target element"
                return PlannerOutput(next_subgoal=subgoal, skill="click_button", skill_params={})
            if any(w in text_lower for w in ("type", "fill", "enter", "input")):
                return PlannerOutput(next_subgoal="Fill in the required text",
                                     skill="fill_form", skill_params={})

            logger.warning(f"Planner JSON parse failed: {text[:200]}")
            return PlannerOutput(next_subgoal="interact with page",
                                 skill="click_button", skill_params={})

        return PlannerOutput(
            next_subgoal=str(data.get("next_subgoal", "interact with page"))[:100],
            skill=data.get("skill", "click_button"),
            skill_params=data.get("skill_params", {}),
        )

    @staticmethod
    def _cache_key(task_desc: str, completed_waypoints: list[str]) -> str:
        return f"{task_desc}|||{','.join(sorted(completed_waypoints))}"


def build_planner(config: dict, use_llm: bool = False) -> BasePlanner:
    if use_llm:
        logger.info("Building QwenPlanner (USE_LLM=true)")
        return QwenPlanner(config)
    else:
        logger.info("Building MockPlanner (USE_LLM=false)")
        return MockPlanner()
