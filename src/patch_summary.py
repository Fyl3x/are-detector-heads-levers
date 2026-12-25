import csv,sys

split = sys.argv[1]

with open(f"results/patch_{split}.csv", "r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = []
    for row in reader:
        rows.append(row)


conds = [("clean","-1"), ("none","-1"), ("at","-1")] + [("random", str(s)) for s in range(5)] + [("all","-1")]
for cond, seed in conds:
    rs = []
    for r in rows:
        if r["cond"] == cond and r["seed"] == seed:
            rs.append(r)
    hit = sum(int(r["hit"]) for r in rs)
    correct = sum(int(r["correct"]) for r in rs)
    unreadable = sum(int(r["unreadable"]) for r in rs)
    print(cond, seed, len(rs), "hit", hit, "correct", correct, "unreadable", unreadable)