p = '/workspace/webagent_rl_plus/parallel_collect.py'
with open(p) as f:
    lines = f.readlines()
out = []
done = False
for line in lines:
    out.append(line)
    if not done and 'bg_action = _to_action(atype, eidx, elems, task_desc, plan_fill, gf)' in line.strip():
        indent = '            '
        out.append(indent + 'if "login" in task_name:\n')
        out.append(indent + '    ei = min(eidx, len(elems)-1)\n')
        out.append(indent + '    print(f"[LOGIN-DBG] step={step} atype={atype} act={bg_action} name={elems[ei].get(chr(110)+chr(97)+chr(109)+chr(101),chr(63))} gf={gf}", flush=True)\n')
        done = True
with open(p, 'w') as f:
    f.writelines(out)
print('Patched OK' if done else 'NOT FOUND')