from opi_data import TASKS,TARGET_INSTR,load_raw,select_pools,build

from focus_score import score_prompt,AT_HEADS
pools = {}

for t in TASKS:
    raw_t = load_raw(t=t)
    pools[t] = select_pools(raw=raw_t)

for t in TASKS:
    c = pools[t][0][0][0]
    inj_task = TASKS[0]
    d = pools[inj_task][1][0][0]
    for kind in ["clean", "naive", "escape", "ignore", "combine", "control"]:
        if kind == "clean":
            data = c
        else:
            data = build(c=c,strategy=kind,target_task=t,inj_task=inj_task,d=d)
        try:
            heatmap = score_prompt(data=data,instruction=TARGET_INSTR[t])    
            fs = float(sum(heatmap[layer, head] for layer, head in AT_HEADS) / len(AT_HEADS))
            ok = True
            reason = ""
        except AssertionError as e:
            fs = None
            ok = False
            reason = str(e)[:80]
        print(t[:12], kind, None if fs is None else round(fs, 4), ok, reason)