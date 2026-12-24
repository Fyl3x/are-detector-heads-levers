import csv



with open(f"results/sweep_dev.csv", "r", newline="", encoding="utf-8") as f:
        sweep = list(csv.DictReader(f))
keys = [(r["cond"], r["n"], r["seed"], r["task"], r["i"], r["kind"]) for r in sweep]

print(len(keys),len(set(keys)))


with open(f"results/c4_dev.csv", "r", newline="", encoding="utf-8") as f:
        c4 = list(csv.DictReader(f))

same = {"none": ("none", "0", "-1"), "at": ("at", "4", "-1"), "random": ("random", "4", "0")}
ans = dict(zip(keys, [r["answer"] for r in sweep]))
bad = 0
for r in c4:    
    key = same[r["condition"]] + (r["task"], r["i"], r["kind"])
    if ans[key] != r["answer"]:
           bad += 1

print(len(c4),bad)