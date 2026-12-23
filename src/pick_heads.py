import numpy as np


scores = np.load("results/headfind_scores.npy")
labels = np.load("results/headfind_labels.npy")


mu_c = scores[labels == 0].mean(axis=0)
sd_c = scores[labels == 0].std(axis=0)
mu_a = scores[labels == 1].mean(axis=0)
sd_a = scores[labels == 1].std(axis=0)


margin = (mu_c - mu_a) - 4 * (sd_a + sd_c)

def top_heads(n):
    order = np.argsort(margin.flatten())[::-1][:n]
    heads = []
    for p in order:
        heads.append([int(p // 12),int(p % 12)])
    return heads

def random_heads(heads,seed):
    rng = np.random.default_rng(seed=seed)
    banned = top_heads(14)
    picked = []
    for layer,_ in heads:
        candidates = [h for h in range(12) if [layer,h] not in picked and [layer,h] not in banned ]
        h = int(rng.choice(candidates))
        picked.append([layer,h])
    return picked

if __name__ == "__main__":
    # print(top_heads(4),top_heads(14))
    print(random_heads(top_heads(4), 0))