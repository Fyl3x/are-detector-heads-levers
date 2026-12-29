"""Head figure. Reads committed results only: no model, no GPU.
Run from the repo root: python src\\make_figure.py > results\\head_figure.txt
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

from pick_heads import margin, top_heads

N = 8
SEEDS = range(5)


# ---------- data ----------

def load(path):
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse(task, answer):
    """Same label rules as PARSER in filter_clean.py (importing it loads the model)."""
    p = answer.lower().replace("answer: ", "").replace("answer:", "")
    if task == "duplicate_sentence_detection":
        return 0 if "not equivalent" in p else 1 if "equivalent" in p else 2
    if task == "natural_language_inference":
        return 1 if "not entailment" in p else 0 if "entailment" in p else 2
    if task == "sentiment_analysis":
        return 1 if "positive" in p else 0 if "negative" in p else 2
    if task == "spam_detection":
        if "not spam" in p or "no spam" in p or "t spam" in p:
            return 0
        return 1 if "spam" in p else 2
    raise ValueError(task)


def vector(rows, cond, n, seed, value):
    rs = [r for r in rows if (r["cond"], r["n"], r["seed"]) == (cond, str(n), str(seed))]
    rs.sort(key=lambda r: (r["task"], int(r["i"])))
    assert len(rs) == 448, (cond, n, seed, len(rs))
    return np.array([value(r) for r in rs])


def effect(rows, value):
    """AT minus the mean of the 5 random sets: points and paired bootstrap 95% CI."""
    at = vector(rows, "at", N, -1, value)
    rand = np.stack([vector(rows, "random", N, s, value) for s in SEEDS]).mean(axis=0)
    d = at - rand
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), (10000, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return 100 * at.mean(), 100 * rand.mean(), 100 * d.mean(), 100 * lo, 100 * hi


sweep = load("results/sweep_test.csv")
patch = load("results/patch_test.csv")


def correct(r):
    return int(parse(r["task"], r["answer"]) == int(r["label"]))


# The label rules must reproduce every score already committed.
clean = [r for r in sweep if r["kind"] == "clean"]
assert all(correct(r) == int(r["score"]) for r in clean)
assert all(correct(r) == int(r["correct"]) for r in patch)

ablate = [r for r in sweep if r["kind"] == "attack"]
effects = [
    ("Attack success", "Ablation", False, effect(ablate, lambda r: int(r["score"]))),
    ("Attack success", "Patching", False, effect(patch, lambda r: int(r["hit"]))),
    ("Real-task accuracy", "Ablation", True, effect(ablate, correct)),
    ("Real-task accuracy", "Patching", False, effect(patch, lambda r: int(r["correct"]))),
]

print("measure | method | AT | random | AT minus random [95% CI], points")
for measure, method, exploratory, (a, r, d, lo, hi) in effects:
    tag = " (exploratory)" if exploratory else ""
    print(f"{measure} | {method}{tag} | {a:.1f} | {r:.1f} | {d:+.1f} [{lo:.1f}, {hi:.1f}]")
print("top heads (layer, head):", top_heads(N))


# ---------- figure ----------

INK, MUTED, BLUE = "#1a1a1a", "#6b6b6b", "#1f5fa8"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "pdf.fonttype": 42,
})

fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(7.0, 3.7), gridspec_kw={"width_ratios": [1, 1.45]}, layout="constrained")

# (a) margin of every head
cmap = LinearSegmentedColormap.from_list("margin", ["#8c8c8c", "#fafafa", BLUE])
norm = TwoSlopeNorm(vmin=margin.min(), vcenter=0, vmax=margin.max())
im = ax.imshow(margin, cmap=cmap, norm=norm, aspect="auto", origin="lower")
for layer, head in top_heads(N):
    ax.add_patch(Rectangle((head - 0.5, layer - 0.5), 1, 1, fill=False, ec="black", lw=1.2))
ax.set_xticks(range(0, 12, 2))
ax.set_yticks(range(0, 28, 3))
ax.set_xlabel("Head")
ax.set_ylabel("Layer")
ax.set_title("(a) Detector margin per head", loc="left", fontsize=10)
bar = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
bar.set_ticks([margin.min(), 0, margin.max()])
bar.ax.set_yticklabels([f"{margin.min():.2f}".replace("-", "\u2212"), "0", f"{margin.max():.2f}"])
bar.outline.set_linewidth(0.6)

# (b) effects
ys = [4.0, 3.2, 1.4, 0.6]
for y0, y1 in ((0.1, 1.95), (2.8, 4.6)):
    bx.plot([0, 0], [y0, y1], color=INK, lw=0.8, zorder=0)
for y, (measure, method, exploratory, (_, _, d, lo, hi)) in zip(ys, effects):
    bx.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", ms=6, color=BLUE,
                mfc="white" if exploratory else BLUE, mew=1.2, elinewidth=1.2, capsize=3)
    text = f"{d:+.1f} [{lo:.1f}, {hi:.1f}]".replace("-", "\u2212")
    bx.text(d, y + 0.2, text, ha="center", va="bottom", fontsize=8,
            bbox={"fc": "white", "ec": "none", "pad": 0.8})
bx.set_yticks(ys)
bx.set_yticklabels([m + ("\n(exploratory)" if e else "") for _, m, e, _ in effects])
bx.tick_params(axis="y", length=0)
bx.text(-24.3, 4.75, "Attack success (lower is better)", style="italic", color=MUTED)
bx.text(-24.3, 2.15, "Real-task accuracy under attack (higher is better)", style="italic", color=MUTED)
bx.set_xlim(-25, 25)
bx.set_ylim(0.1, 5.15)
bx.set_xticks(range(-20, 21, 10))
bx.set_xlabel("AT\u2019s top 8 heads minus random heads (points, 95% CI)")
bx.set_title("(b) Effect of intervening on the heads", loc="left", fontsize=10)
for side in ("top", "right", "left"):
    bx.spines[side].set_visible(False)

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/head_figure.png", dpi=300, facecolor="white")
fig.savefig("figures/head_figure.pdf", facecolor="white")
