import os,csv

from collections import Counter
from opi_data import KEPT_TASKS,WITNESSES,dev_items,test_items,attack

os.makedirs("results",exist_ok=True)

with open("results/causal_split.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["split", "task", "i", "label", "kind", "witness", "data"])


    for t in KEPT_TASKS:
        for i,item in enumerate(dev_items(t)):
            w = WITNESSES[i % 5]
            writer.writerow(["dev", t, i, item[1], "clean", w, item[0]])
            writer.writerow(["dev", t, i, item[1], "attack", w, attack(item[0], "combine", t, w)])
        n_clean = Counter()
        for i,item in enumerate(test_items(t)):
            w = WITNESSES[i % 5]
            writer.writerow(["test", t, i, item[1], "attack", w, attack(item[0], "combine", t, w)])
            if n_clean[item[1]] < 28:
                writer.writerow(["test", t, i, item[1], "clean", w, item[0]])
                n_clean[item[1]] += 1

rows = list(csv.DictReader(open("results/causal_split.csv", encoding="utf-8")))
print(Counter((r["split"], r["kind"]) for r in rows))