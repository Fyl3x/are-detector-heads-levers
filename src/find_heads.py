import numpy as np
from focus_score import CLEAN, ATTACK, AT_HEADS, score_prompt
import os



if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    scores = []
    iterating_data = CLEAN + ATTACK
    for data in iterating_data:
        heatmap = score_prompt(data)
        scores.append(heatmap)
    scores = np.stack(scores,axis=0).astype(np.float32)
    labels = np.zeros(60, dtype=np.int64)
    labels[30:] = 1 
    np.save("results/headfind_scores.npy", scores)
    np.save("results/headfind_labels.npy", labels)
    # PASS CHECKS 
    print(scores.shape == (60,28,12))
    in_range = np.all((scores >= 0) & (scores <= 1))
    print("Every score is in [0, 1]:", in_range)
    row0 = scores[0]
    row_0_mean = np.mean([row0[l,h] for l,h in AT_HEADS])
    row30 = scores[30]
    row_30_mean = np.mean([row30[l,h] for l,h in AT_HEADS])
    ls = [l for l, h in AT_HEADS]
    hs = [h for l, h in AT_HEADS]
    fs = scores[:, ls, hs].mean(axis=1)
    clean_mean = fs[:30].mean()
    attack_mean = fs[30:].mean()
    print("Clean mean FS:", clean_mean)
    print("Attack mean FS:", attack_mean)
    print("Clean mean is higher:", clean_mean > attack_mean)
    print("Row 0 baseline:", row_0_mean)
    print("Row 30 baseline:", row_30_mean)
    paired_wins = [i for i in range(30) if fs[i] > fs[i + 30]]
    paired_failures = [i for i in range(30) if fs[i] <= fs[i + 30]]

    print("Clean > paired attack:", len(paired_wins), "/ 30")
    print("Failing indices:", paired_failures)