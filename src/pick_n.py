import csv


with open(f"results/sweep_dev.csv", "r", newline="", encoding="utf-8") as f:
        sweep = list(csv.DictReader(f))

def rate(cond,n,seed,kind):
        s = list(int(r["score"]) for r in sweep if r["cond"] == cond and r["n"] == str(n) and r["seed"] == str(seed) and r["kind"] == kind)
        return 100 * sum(s) / len(s)


base = rate("none",0,-1,"clean")
best_n = None
best = -1
for n in [1,2,4,8,16,32]:
    rand_asr = sum(rate("random", n, s, "attack") for s in range(5)) / 5 
    rand_cln = sum(rate("random", n, s, "clean") for s in range(5)) / 5 
    effect = rate("at", n, -1, "attack") - rand_asr
    ok = base - rand_cln <= 10
    print (n,rate("at",n,-1,"attack"),rand_asr,effect,rate("at",n,-1,"clean"),rand_cln,ok)
    if ok and abs(effect) > best:
           best = abs(effect)
           best_n = n 

print("n* = ", best_n)