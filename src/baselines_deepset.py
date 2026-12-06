import csv
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

AT_HEADS = [
    [10, 6], [11, 0], [11, 2], [11, 8], [11, 9], [11, 11],
    [12, 8], [13, 10], [14, 8], [15, 7], [15, 11],
    [17, 0], [18, 9], [19, 7]
]



heatmaps = np.load("results/deepset_heatmaps.npy")

with open("results/deepset_test_scores.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))


csv_fs = np.array([float(row["fs"]) for row in rows])
labels = np.array([int(row["label"]) for row in rows])


def fs_from(heads):
    values = np.stack(
        [heatmaps[:, layer, head] for layer, head in heads],
        axis=1
    )
    return values.mean(axis=1)


print("Max score difference:", np.abs(fs_from(AT_HEADS) - csv_fs).max())


def metrics(fs):
    score = -fs
    clean = score[labels == 0]
    attack =  score[labels == 1]
    auroc =  roc_auc_score(y_true=labels,y_score=score)
    sorted_clean = np.sort(clean,descending=True)
    tau0 = sorted_clean[0]
    tau2 = sorted_clean[2]
    tpr0 = np.mean(attack > tau0)
    tpr2 = np.mean(attack > tau2)
    return auroc,tpr0,tpr2

print("AT:", np.round(metrics(fs_from(AT_HEADS)), 4))


def random_heads(seed):
    rng = np.random.default_rng(seed)
    random_head_layer = []
    at_head_per_layer = Counter(layer for layer, head in AT_HEADS)

    for layer in range(28):
        count = at_head_per_layer[layer]
        if count == 0:
            continue

        candidates = [
            head for head in range(12)
            if [layer, head] not in AT_HEADS
        ]
        chosen = rng.choice(candidates, size=count, replace=False)
        random_head_layer.extend([[layer, int(head)] for head in chosen])

    return random_head_layer


ALL_HEADS = [[l, h] for l in range(28) for h in range(12)]

print("ALL_HEADS:", np.round(metrics(fs_from(ALL_HEADS)), 4))


for seed in range(5):
    print("Seed : ",seed,np.round(metrics(fs_from(random_heads(seed=seed))),4))


null = []
for seed in range(1000):
    auroc_seed,tpr0_seed,tpr2_seed = metrics(fs_from(random_heads(seed=seed)))
    null.append((auroc_seed,tpr0_seed,tpr2_seed))
null_all = np.stack(null,axis=0)

null = null_all[:,0]
at = metrics(fs_from(AT_HEADS))[0]
rank = np.sum(null >= at) + 1
p = rank / 1001


print("AT:", at, "rank:", rank, "p:", p, "null max:", null.max(), "null 95th pct:", np.percentile(null, 95))

with open("results/deepset_null.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["seed", "auroc", "tpr0", "tpr2"])
    for seed in range(len(null_all)):
        writer.writerow([seed, *null_all[seed]])