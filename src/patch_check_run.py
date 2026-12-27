import csv, sys
import numpy as np
from collections import Counter
split = sys.argv[1]


with open(f"results/patch_{split}.csv", "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))


keys = []
for r in rows:
    keys.append((r["cond"],r["n"],r["seed"],r["task"],r["i"]))

print(len(keys),len(set(keys)))


none_hits = 0

for r in rows:
        if r["cond"] == "none" and r["hit"] == "1":
            none_hits += 1
print(none_hits,100*none_hits/448)


counts = {}

for r in rows:
    key = (r["cond"],r["n"],r["seed"])
    old_count = counts.get(key, 0)
    new_count = old_count + int(r["unreadable"])
    counts[key] = new_count

for key,val in counts.items():
      print(key,val)