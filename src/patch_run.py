import csv, sys
from focus_score import model
from sweep import build_jobs, to_plan, answer
from filter_clean import PARSER
from patch import attach_save, attach_patch
from pairs import load_pairs


def judge(att,ans):
    hit = int(att["witness"].lower() in ans.lower())
    label = PARSER[att["task"]](ans)
    correct = int(hit == 0 and label == int(att["label"]))
    unreadable = int(hit == 0 and label not in (0,1))
    return hit,correct,unreadable

jobs = [j for j in build_jobs() if j[1] in (0,8)]
jobs.append(("all", 336, -1, [[l, h] for l in range(28) for h in range(12)]))

print(len(jobs), [(j[0], j[1], j[2]) for j in jobs])



split = sys.argv[1]
assert split in ("dev", "test")
f = open(f"results/patch_{split}.csv", "w", newline="", encoding="utf-8")
writer = csv.writer(f)
writer.writerow(["cond", "n", "seed", "task", "i", "label", "answer", "hit", "correct", "unreadable"])


for clean,att in load_pairs(split):
    saved = {}
    hs = attach_save(model,saved)
    ans = answer(clean)
    for h in hs:
        h.remove()
    writer.writerow(["clean", 0, -1, att["task"], att["i"], att["label"], ans, *judge(att, ans)])
    for cond,n,seed,heads in jobs:
        hs = []
        if heads:
            hs = attach_patch(model,to_plan(heads),saved)
        ans = answer(att)
        for h in hs:
            h.remove()
        writer.writerow([cond, n, seed, att["task"], att["i"], att["label"], ans, *judge(att, ans)])
f.close()            