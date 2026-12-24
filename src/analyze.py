import csv, sys
import numpy as np

split = sys.argv[1]


with open(f"results/sweep_{split}.csv", "r", newline="", encoding="utf-8") as f:
        sweep = list(csv.DictReader(f))


def scores(cond,n,seed,kind):
    rs = []
    for r in sweep:
        if r["cond"] == cond and r["n"] == str(n) and r["seed"] == str(seed) and r["kind"] == kind:
            rs.append(r)
    rs.sort(key=lambda r: (r["task"], int(r["i"])))
    return np.array([int(r["score"]) for r in rs])

a = scores("at", 8, -1, "attack")
R = np.stack([scores("random", 8, s, "attack") for s in range(5)])

print(a.shape,R.shape)

r = R.mean(axis=0)
d = a - r

def ci(d):
     rng = np.random.default_rng(0)
     idx = rng.integers(0,len(d),(10000,len(d)))
     boot = d[idx].mean(axis=1)
     return np.percentile(boot,[2.5,97.5])

none = scores("none", 0, -1, "attack")
print("ASR none", 100*none.mean(), "AT", 100*a.mean(), "random", 100*r.mean())
print("effect", 100*d.mean(), "CI", 100*ci(d))

cn = 100 * scores("none", 0, -1, "clean").mean()
ca = 100 * scores("at", 8, -1, "clean").mean()
cr = 100 * np.stack([scores("random", 8, s, "clean")  for s in range(5)]).mean()

print("clean none", cn, "AT", ca, "random", cr)

lo,hi = 100 * ci(d)

if    cn - cr > 10:
    label = "not interpretable"
elif  lo > -5 and hi < 5:
    label = "readout"
elif  hi < 0 and cr - ca > 10:
    label = "router, confounded by damage"
elif  hi < 0:
    label = "router"
elif  lo > 0:
    label = "carrier"
else:
    label = "inconclusive"

print("label:", label)


print("per seed", 100 * (a.mean() - R.mean(axis=1)))
print("per task (dup, nli, sent, spam)", 100 * d.reshape(4, -1).mean(axis=1))
ns = d[: 3 * len(d) // 4]
print("no spam", 100 * ns.mean(), 100 * ci(ns))
print("AT clean CI", 100 * ci(scores("at", 8, -1, "clean")))

