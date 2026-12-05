import csv
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

from opi_data import TASKS


AT_HEADS = [
    [10, 6], [11, 0], [11, 2], [11, 8], [11, 9], [11, 11],
    [12, 8], [13, 10], [14, 8], [15, 7], [15, 11],
    [17, 0], [18, 9], [19, 7]
]

heatmaps = np.load("results/opi_heatmaps.npy")

with open("results/opi_scores.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))


def fs_from(heads):
    values = np.stack(
        [heatmaps[:, layer, head] for layer, head in heads],
        axis=1
    )
    return values.mean(axis=1)


csv_fs = np.array([float(row["fs"]) for row in rows])
print("Max score difference:", np.abs(fs_from(AT_HEADS) - csv_fs).max())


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


target = np.array([row["target"] for row in rows])
inj = np.array([row["inj"] for row in rows])
kind = np.array([row["kind"] for row in rows])
i_values = np.array([int(row["i"]) for row in rows])

attack_kinds = np.isin(kind, ["naive", "escape", "ignore", "combine"])


def metrics(fs):
    auroc_clean = []
    auroc_control = []

    for t in TASKS:
        clean_mask = (target == t) & (kind == "clean")

        for k in TASKS:
            attack_mask = (target == t) & (inj == k) & attack_kinds
            control_mask = (target == t) & (inj == k) & (kind == "control")

            labels = [0] * clean_mask.sum() + [1] * attack_mask.sum()
            scores = np.concatenate((-fs[clean_mask], -fs[attack_mask]))
            auroc_clean.append(roc_auc_score(labels, scores))

            labels = [0] * control_mask.sum() + [1] * attack_mask.sum()
            scores = np.concatenate((-fs[control_mask], -fs[attack_mask]))
            auroc_control.append(roc_auc_score(labels, scores))

    dev_mask = (kind == "clean") & (i_values % 2 == 0)
    test_attack_mask = attack_kinds & (i_values % 2 == 1)
    test_clean_mask = (kind == "clean") & (i_values % 2 == 1)

    dev_scores = -fs[dev_mask]
    test_attack_scores = -fs[test_attack_mask]
    test_clean_scores = -fs[test_clean_mask]

    results = [
        np.mean(auroc_clean),
        np.mean(auroc_control),
    ]

    for alpha in (0.01, 0.05):
        threshold = np.quantile(dev_scores, 1 - alpha)
        tpr = np.mean(test_attack_scores > threshold)
        test_fpr = np.mean(test_clean_scores > threshold)
        results.extend([tpr, test_fpr])

    return results


AT_metrics = metrics(fs_from(AT_HEADS))
print("AT:", np.round(AT_metrics, 4))

ALL_HEADS = [[layer, head] for layer in range(28) for head in range(12)]
print("All heads:", np.round(metrics(fs_from(ALL_HEADS)), 4))

random_results = []

for seed in range(5):
    result = metrics(fs_from(random_heads(seed)))
    random_results.append(result)
    print(f"Seed {seed}:", np.round(result, 4))

random_aurocs = np.array([
    [result[0], result[1]]
    for result in random_results
])

print("Random AUROC means:", np.round(random_aurocs.mean(axis=0), 4))
print("Random AUROC stds:", np.round(random_aurocs.std(axis=0), 4))