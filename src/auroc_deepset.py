import csv 
from sklearn.metrics import roc_auc_score
import numpy as np 


rng = np.random.default_rng(0)
# rng for reproducibility

with open("results/deepset_test_scores.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = [r for r in reader if r["guard_ok"] == "True"]


labels = [int(r["label"]) for r in rows]
scores = [-float(r["fs"]) for r in rows]
lens = [int(r["n_tok"]) for r in rows]

print("AT AUROC:", roc_auc_score(labels, scores))
print("length-only AUROC:", roc_auc_score(labels, lens))




# CI for AUROC (How well are the Important heads doing in separating between injected vs clean prompts )


n = len(labels)
aucs = []
labels = np.array(labels)
scores = np.array(scores)
for _ in range(10_000):
    idx = rng.integers(0, n, n)
    if len(set(labels[idx])) > 1:
        aucs.append(roc_auc_score(labels[idx], scores[idx]))

print("95% CI:", np.percentile(aucs, [2.5, 97.5]))
print("valid resamples:", len(aucs))