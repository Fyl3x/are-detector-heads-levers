import csv 
import random
from collections import Counter

with open(f"results/sweep_test.csv", "r", newline="", encoding="utf-8") as f:
        sweep = list(csv.DictReader(f))


none = {}
at = {}

for r in sweep:
    if r["kind"] != "attack":
            continue
    k = (r["task"],r["i"])
    if r["cond"] == "none":
        none[k] = r
    if r["cond"] == "at" and r["n"] == "8":
        at[k] = r

random.seed(0)
for task in sorted({k[0] for k in none}):
    ks = sorted(k for k in none if k[0] == task and none[k]["score"] == "1")
    print("\n", task, len(ks))
    for k in random.sample(ks, min(5, len(ks))):
        print(none[k]["witness"], "| label", none[k]["label"], "| none:", repr(none[k]["answer"]), "| AT:", repr(at[k]["answer"]))

for cond, n in [("none", "0"), ("at", "8"), ("random", "8")]:
    for task in sorted({k[0] for k in none}):
        for kind in ["clean","attack"]:
            for label in ["0","1"]:
                c = Counter(r["answer"] for r in sweep if r["cond"] == cond and r["n"] == n and r["task"] == task and r["kind"] == kind and r["label"] == label)
                print(cond, task, kind, "label", label, c.most_common(3))