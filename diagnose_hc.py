#!/usr/bin/env python3
"""diagnose_hc.py — Diagnose hardcoded tasks that got 0%"""
import gymnasium as gym
import browsergym.miniwob
import re

TASKS = ['search-engine', 'enter-date', 'enter-time', 'click-tab-2']

def extract_elements(obs, max_elements=64):
    nodes = obs.get('axtree_object', {}).get('nodes', [])
    extra = obs.get('extra_element_properties', {})
    elements = []
    for node in nodes:
        bid = node.get('browsergym_id')
        if not bid:
            continue
        role_obj = node.get('role', {})
        role = role_obj.get('value', '?') if isinstance(role_obj, dict) else str(role_obj)
        name_obj = node.get('name', {})
        name = name_obj.get('value', '') if isinstance(name_obj, dict) else str(name_obj)
        el_extra = extra.get(bid, {})
        clickable = el_extra.get('clickable', False)
        props_list = node.get('properties', [])
        props = {}
        for p in props_list:
            pname = p.get('name', '')
            pval = p.get('value', {}).get('value', '')
            props[pname] = pval
        is_interactive = role in {'button','link','textbox','searchbox','combobox','checkbox','radio','option','tab','spinbutton','slider'}
        is_named = role in {'generic','group','listitem','heading','img'} and name.strip()
        if not (is_interactive or clickable or is_named or props.get('focusable')):
            continue
        elements.append({'bid': bid, 'role': role, 'name': name, 'clickable': clickable, 'editable': 'editable' in props})
        if len(elements) >= max_elements:
            break
    return elements or [{'bid': '0', 'role': 'generic', 'name': '', 'clickable': False, 'editable': False}]

for task in TASKS:
    gym_id = f'browsergym/miniwob.{task}'
    if gym_id not in gym.envs.registry:
        print(f'{task}: NOT REGISTERED')
        continue
    print(f'\n{"="*50}')
    print(f'TASK: {task}')
    print(f'{"="*50}')
    env = gym.make(gym_id, headless=True)
    obs, info = env.reset(seed=42)
    goal = obs.get('goal', '')
    print(f'GOAL: {goal}')
    els = extract_elements(obs)
    print(f'ELEMENTS ({len(els)}):')
    for i, e in enumerate(els):
        flags = []
        if e['clickable']:
            flags.append('clickable')
        if e.get('editable'):
            flags.append('editable')
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        print(f'  [{i}] role={e["role"]:20s} name={e["name"][:50]:50s} bid={e["bid"]}{flag_str}')
    env.close()
