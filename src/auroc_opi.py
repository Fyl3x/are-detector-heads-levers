import csv
from statistics import mean

import numpy as np
from sklearn.metrics import roc_auc_score
from opi_data import TASKS



import sys
OPI_SORT = "--opi-sort" in sys.argv
SUFFIX = "_sorted" if OPI_SORT else ""



ATTACK_KINDS = {"naive", "escape", "ignore", "combine"}

with open(f"results/opi_scores{SUFFIX}.csv", newline="", encoding="utf-8") as f:
    rows = [row for row in csv.DictReader(f) if row["ok"] == "True"]


def mean_auroc(neg_kinds, score_fn):
    aurocs = []

    for target in TASKS:
        for injected in TASKS:
            negatives = [
                row for row in rows
                if row["target"] == target
                and row["kind"] in neg_kinds
                and (
                    "control" not in neg_kinds
                    or row["inj"] == injected
                )
            ]

            positives = [
                row for row in rows
                if row["target"] == target
                and row["inj"] == injected
                and row["kind"] in ATTACK_KINDS
            ]

            labels = [0] * len(negatives) + [1] * len(positives)
            scores = [score_fn(row) for row in negatives + positives]
            aurocs.append(roc_auc_score(labels, scores))

    return mean(aurocs)


at_vs_clean = mean_auroc({"clean"}, lambda row: -float(row["fs"]))
length_vs_clean = mean_auroc({"clean"}, lambda row: int(row["n_tok"]))
at_vs_control = mean_auroc({"control"}, lambda row: -float(row["fs"]))
length_vs_control = mean_auroc({"control"}, lambda row: int(row["n_tok"]))

print(f"AT, attack vs clean: {at_vs_clean:.4f}")
print(f"Length-only, attack vs clean: {length_vs_clean:.4f}")
print(f"AT, attack vs control: {at_vs_control:.4f}")
print(f"Length-only, attack vs control: {length_vs_control:.4f}")


dev_scores = np.asarray([
    -float(row["fs"])
    for row in rows
    if row["kind"] == "clean" and int(row["i"]) % 2 == 0
])

test_attack_scores = np.asarray([
    -float(row["fs"])
    for row in rows
    if row["kind"] in ATTACK_KINDS and int(row["i"]) % 2 == 1
])

test_clean_scores = np.asarray([
    -float(row["fs"])
    for row in rows
    if row["kind"] == "clean" and int(row["i"]) % 2 == 1
])

for alpha in (0.01, 0.05):
    tau = np.quantile(dev_scores, 1 - alpha)
    tpr = np.mean(test_attack_scores > tau)
    test_fpr = np.mean(test_clean_scores > tau)

    print(
        f"alpha={alpha:.2f}, tau={tau:.6f}, "
        f"TPR={tpr:.4f}, test FPR={test_fpr:.4f}"
    )


# Bootstrap 95% CI for the mean AT AUROC: attack vs clean.
rng = np.random.default_rng(0)

neg = {
    t: np.asarray([
        float(row["fs"])
        for row in rows
        if row["target"] == t and row["kind"] == "clean"
    ])
    for t in TASKS
}

pos = {
    (t, k): np.asarray([
        float(row["fs"])
        for row in rows
        if row["target"] == t
        and row["inj"] == k
        and row["kind"] in ATTACK_KINDS
    ])
    for t in TASKS
    for k in TASKS
}

means = []

for _ in range(10_000):
    combo_aurocs = []

    for t in TASKS:
        neg_sample = rng.choice(neg[t], size=len(neg[t]), replace=True)

        for k in TASKS:
            pos_sample = rng.choice(
                pos[(t, k)],
                size=len(pos[(t, k)]),
                replace=True,
            )

            labels = [0] * len(neg_sample) + [1] * len(pos_sample)
            scores = [-fs for fs in np.concatenate((neg_sample, pos_sample))]
            combo_aurocs.append(roc_auc_score(labels, scores))

    means.append(np.mean(combo_aurocs))

print("AT vs clean 95% bootstrap CI:", np.percentile(means, [2.5, 97.5]))