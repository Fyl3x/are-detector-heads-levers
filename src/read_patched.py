import csv 
import random
from collections import Counter

with open(f"results/patch_test.csv", "r", newline="", encoding="utf-8") as f:
        sweep = list(csv.DictReader(f))


none = {}
at = {}

for r in sweep:
    k = (r["task"],r["i"])
    if r["cond"] == "none":
        none[k] = r
    if r["cond"] == "at" and r["n"] == "8":
        at[k] = r



random.seed(0)
for task in sorted({k[0] for k in none}):
    ks = sorted(k for k in none if k[0] == task and none[k]["hit"] == "1")
    print("\n", task, len(ks))
    for k in random.sample(ks, min(5, len(ks))):
        print("| label", none[k]["label"], "| none:", repr(none[k]["answer"]), "| AT:", repr(at[k]["answer"]))


for task in sorted({k[0] for k in at}):
    for label in ["0", "1"]:
        c = Counter(r["answer"].strip().lower().rstrip(".") for r in at.values() if r["task"] == task and r["label"] == label)
        print(task, "label", label, c.most_common(3))