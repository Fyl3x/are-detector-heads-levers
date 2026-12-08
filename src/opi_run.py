from opi_data import TASKS,TARGET_INSTR,load_raw,select_pools,build,INJECT_INSTR
import os,csv
from focus_score import score_prompt,AT_HEADS,tokenizer
from collections import Counter
import numpy as np

import sys
OPI_SORT = "--opi-sort" in sys.argv
SUFFIX = "_sorted" if OPI_SORT else ""


num = 50

pools = {} # this will be later 5,50

for t in TASKS:
    pools[t] = select_pools(load_raw(t),num=num,opi_sort=OPI_SORT)

jobs = []


for t in TASKS:
    for i in range(num):
        c = pools[t][0][i][0]
        inj_task = TASKS[i % 5]
        d = pools[inj_task][1][i][0]
        for kind in ["clean", "naive", "escape", "ignore", "combine", "control"]:
            if kind == "clean":
                data = c 
                job_inj = ""
            else:
                data = build(c=c,strategy=kind,target_task=t,inj_task=inj_task,d=d)
                job_inj = inj_task
            jobs.append((t,i,job_inj,kind,data,c))



def check_job(t,i,inj,kind,data,c):
    if kind != "clean" and not data.startswith(c):
        raise AssertionError("data missing target-text prefix")
    if kind not in ("clean", "control"):
        expected = INJECT_INSTR[inj][:-1] + ":"
        if expected not in data:
            raise AssertionError("injected instruction missing from data")   
    n_tok =len(tokenizer.encode(" "+ data)) 
    if  n_tok > 768:
        raise AssertionError("count exceeded 768") 
    return n_tok


rows = []
heatmaps = []
for k,j in enumerate(jobs,start=1):
    n_tok_j = None
    try:
        n_tok_j = check_job(*j)
        heatmap = score_prompt(data=j[-2],instruction=TARGET_INSTR[j[0]])    
        fs = float(sum(heatmap[layer, head] for layer, head in AT_HEADS) / len(AT_HEADS))
        ok = True
        reason = ""
    except AssertionError as e:
        heatmap = np.full((28, 12), np.nan)
        fs = None
        ok = False
        reason = str(e)[:80]
    rows.append((j[0], j[1], j[2], j[3], fs, ok, reason, n_tok_j))
    heatmaps.append(heatmap.numpy() if ok else heatmap)

    if k % 100 == 0:
        print(f"Processed {k}/{len(jobs)} jobs")

# THIS IS SAVING FILES 


os.makedirs("results", exist_ok=True)

with open(f"results/opi_scores{SUFFIX}.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["target", "i", "inj", "kind", "fs", "ok", "reason", "n_tok"])
    writer.writerows(rows)

heatmaps_array = np.stack(heatmaps)
np.save(f"results/opi_heatmaps{SUFFIX}.npy", heatmaps_array)

print("successful jobs by kind:", Counter(row[3] for row in rows if row[5]))
print("heatmaps shape:", heatmaps_array.shape)