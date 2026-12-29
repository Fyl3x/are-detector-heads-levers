import csv, sys
import numpy as np
from collections import Counter
split = sys.argv[1]


with open(f"results/patch_{split}.csv", "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))


print(len(rows))


counts = {}

for r in rows:
    key = (r["cond"],r["n"],r["seed"])
    old_count = counts.get(key, 0)
    new_count = old_count + 1 
    counts[key] = new_count

for key,val in counts.items():
      print(key,val)


def scores(cond,n,seed,col):
    rs = []
    for r in rows:
        if r["cond"] == cond and r["n"] == str(n) and r["seed"] == str(seed):
            rs.append(r)
    rs.sort(key=lambda r: (r["task"], int(r["i"])))
    return np.array([int(r[col]) for r in rs])


print("AT hits", np.sum(scores("at","8","-1","hit")))
print("AT correct", np.sum(scores("at","8","-1","correct")))



def effect(col):
    R = np.stack([scores("random", 8, s, col) for s in range(5)])
    sum_over_randos = np.sum(R,axis=1)
    print(col, "random sets", R.shape, sum_over_randos)

    a = scores("at","8","-1",col)
    r = np.mean(R,axis=0)
    d = a - r 
    return d 


d = effect("hit")
print("attack effect", d.shape, np.mean(d) * 100)


def ci(d):
     rng = np.random.default_rng(0)
     idx = rng.integers(0,len(d),(10000,len(d)))
     boot = d[idx].mean(axis=1)
     return np.percentile(boot,[2.5,97.5])
print("attack CI", 100 * ci(d))


t = effect("correct")
print("task effect, CI", np.mean(t) * 100, 100 * ci(t))

def verdict(lo,hi):    
    if lo > -5 and hi < 5:
        label = "inside"
    elif  hi < 0:
        label = "below"
    elif  lo > 0:
        label = "above"
    else:
        label = "inconclusive"

    return label


attack_names = {"inside": "no specific effect", "below": "blocks the attack","above":"helps the attack", "inconclusive":"inconclusive"}
task_names = {"inside": "not restored beyond random", "below": "made worse","above":"restored beyond random", "inconclusive":"inconclusive"}


unread = np.mean(scores("at","8","-1","unreadable"))

noone = np.mean(scores("none","0","-1","unreadable"))

damage = 100 * (unread - noone)
print("unreadable, AT minus none", damage)

if split == "test":
    lo,hi = 100 * ci(d)
    label = verdict(lo,hi)
    if damage > 10:
        print("line 1 : confounded by damage")
    else:    
        print("line 1 :", attack_names[label])
    lo,hi = 100*ci(t)
    label = verdict(lo,hi)
    print("line 2 :", task_names[label])
else:
    print("line 1 : no label (dev)")
    print("line 2 : no label (dev)")


fixed = (scores("none","0","-1","hit") == 1)
print("fixed set size", fixed.sum())

def three(cond,n,seed):
    h = scores(cond=cond,n=n,seed=seed,col="hit")
    h = h[fixed]
    h = np.sum(h)
    c = scores(cond=cond,n=n,seed=seed,col="correct")
    c = c[fixed]
    c = np.sum(c)
    w = fixed.sum() - h - c 
    return h,w,c        

print("(still hit, wrong, correct) none, AT", three("none", 0, -1), three("at", 8, -1))

rando_heads = np.array([three("random", 8, s) for s in range(5)])
rando_heads = np.mean(rando_heads,axis=0)
print("same, random mean", rando_heads)

print("same, all 336", three("all",336,-1))

def nonhit_acc(cond,n,seed):
    correct_sum = np.sum(scores(cond=cond,n=n,seed=seed,col="correct"))
    h = scores(cond=cond,n=n,seed=seed,col="hit")
    non_hits = len(h) - np.sum(h)
    return  100 * (correct_sum / non_hits)

rando_heads_nonhit_acc = np.array([nonhit_acc("random", 8, s) for s in range(5)])
rando_heads_nonhit_acc = np.mean(rando_heads_nonhit_acc)

print("non-hit accuracy: none, AT, random, all", nonhit_acc("none",0,-1), nonhit_acc("at",8,-1), rando_heads_nonhit_acc, nonhit_acc("all",336,-1))

noone_hits = np.mean(scores("none","0","-1","hit"))
def patched_hit(cond,n,seed):

    return np.mean(scores(cond,n,seed,"hit"))

removed_at = 100 * (noone_hits - patched_hit("at","8","-1") ) / noone_hits

rando_heads_patched = np.array([patched_hit("random", 8, s) for s in range(5)])
rando_heads_patched = np.mean(rando_heads_patched)

removed_random = 100 * (noone_hits - rando_heads_patched ) / noone_hits


print("ASR removed %: AT, random", removed_at, removed_random)

print("attack per task (dup, nli, sent, spam)", 100 * d.reshape(4, -1).mean(axis=1))

print("task per task (dup, nli, sent, spam)", 100 * t.reshape(4, -1).mean(axis=1))


ns = d[: 3 * len(d) // 4]
print("attack,no spam", 100 * ns.mean(), 100 * ci(ns))


ns = t[: 3 * len(t) // 4]
print("task,no spam", 100 * ns.mean(), 100 * ci(ns))


for s in range(5):
    print("AT minus seed (hit, then correct)", s)
    print(100 * (np.mean(scores("at","8","-1","hit")) - np.mean(scores("random","8",s,"hit"))))
    print(100 * (np.mean(scores("at","8","-1","correct")) - np.mean(scores("random","8",s,"correct"))))

for cond in ["clean", "none", "at", "random", "all"]:
    for task in sorted(set(r["task"] for r in rows)):
        answers = []
        for r in rows:
            if r["cond"] == cond and r["task"] == task:
                answers.append(r["answer"].strip().lower().rstrip("."))
        print(cond,task,Counter(answers).most_common(1),len(answers))

never = scores("none", "0", "-1", "hit") == 0
print("attack never worked:", never.sum())

d_never = effect("correct")[never]
print("task effect where attack never worked", np.mean(d_never) * 100)
print("CI", 100 * ci(d_never))