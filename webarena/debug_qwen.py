#!/usr/bin/env python3
"""debug_qwen.py — что реально генерирует Qwen3 на одной задаче."""
import sys, os
sys.path.insert(0, "/workspace")

import torch
import gymnasium as gym
import browsergym.webarena
from transformers import AutoModelForCausalLM, AutoTokenizer

# Импортируем функции из основного скрипта
sys.path.insert(0, "/workspace/webagent_rl_plus/webarena")
from collect_and_sft_webarena import (
    _extract_elements, _parse_llm_action, _action_to_browsergym,
    SYSTEM_PROMPT, USER_TEMPLATE,
)

print("Loading Qwen3...")
tok = AutoTokenizer.from_pretrained("/models/Qwen3-8B", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "/models/Qwen3-8B", torch_dtype=torch.bfloat16,
    device_map="cuda:0", attn_implementation="eager",
    load_in_4bit=True, trust_remote_code=True,
)
model.eval()
print("Ready.\n")

# Одна задача
env = gym.make("browsergym/webarena.0", headless=True, timeout=30000)
obs, info = env.reset(seed=42)
task_desc = obs.get("goal", info.get("goal", ""))
print(f"TASK: {task_desc}\n")

elements = _extract_elements(obs, 64)
dom_str = "\n".join(e["text"] for e in elements[:32])
print(f"ELEMENTS ({len(elements)}):")
print(dom_str[:500])
print("...\n")

url = obs.get("url", "")
user_msg = USER_TEMPLATE.format(task=task_desc, url=url, dom=dom_str, history="(none)")
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": user_msg},
]

inputs = tok.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_tensors="pt", enable_thinking=True,
).to(model.device)

print("Generating...")
with torch.no_grad():
    out_ids = model.generate(
        inputs, max_new_tokens=2048, do_sample=True,
        temperature=0.3, top_p=0.9, pad_token_id=tok.eos_token_id,
    )
gen = tok.decode(out_ids[0][inputs.shape[1]:], skip_special_tokens=True)

print("\n" + "="*60)
print("RAW QWEN OUTPUT:")
print("="*60)
print(gen)
print("="*60)

parsed = _parse_llm_action(gen)
print(f"\nPARSED: {parsed}")

if parsed:
    bg, atype, eidx, ft = _action_to_browsergym(parsed, elements)
    print(f"BG ACTION: {bg}")
else:
    print(">>> PARSE FAILED — this is why episodes get 0 steps")

env.close()
