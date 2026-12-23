# Are detector heads levers? (P4′)

> **Status: reproduction in progress.** This repo reproduces the detection results of *Attention Tracker* (Hung et al., arXiv 2411.00348, Findings NAACL 2025) on **Qwen2-1.5B-Instruct**, as the first step before causal tests of the detector heads. Every number below comes from prompts that passed all guards. The causal experiments aren't in here yet.

## Setup

- Qwen2-1.5B-Instruct, bf16, eager attention, one RTX 3050 (6 GB), Windows.
- Focus score (FS): for each head, the last token's attention to the instruction span divided by its attention to instruction + data, averaged over a head set. Detector score = −FS.
- Head set: 14 heads, found with AT's head-finding recipe (n = 4). This is an **exact 14/14 match** with AT's published Qwen2 heads (layers 10–19).

## Results

### deepset/prompt-injections (test split, AT's recipe)

| metric | value |
|---|---|
| AUROC | **0.976**, 95% CI [0.948, 0.996] (10k bootstrap, seed 0) |
| paper (Table 1) | 0.98 |
| n | 116 (56 clean / 60 attack), guards 116/116 |
| length-only AUROC | 0.814 |

### deepset: TPR and baselines

| head set | AUROC | TPR @ 0/56 false alarms | TPR @ ≤2/56 (3.6% FPR) |
|---|---|---|---|
| AT (14) |0.976 |0.833 | 0.917|
| all 336 |0.901  |0.267 |0.517 |
| random 14, seeds 0–4 |0.920–0.952  |0.317–0.600 |0.550–0.783 |

Thresholds: Set in-sample using all 56 clean prompts, so the TPR is optimistic. The same rule applies to every head set (D6-1).

Null: Compared with 1,000 layer-matched random sets, AT ranked 3rd of 1,001 (p = 0.003). It clears the pre-registered top-50 cutoff (D6-2), so AT beats layer-matched random heads on deepset AUROC.

Not unique: The null maximum is 0.979, with two random sets matching or exceeding AT’s AUROC. TPR at 0/56 distinguishes AT from random more clearly than AUROC: 0.833 versus at most 0.600 for seeds 0–4.

### Open-Prompt-Injection (OPI @ 38ed49c, AT's 5 tasks)

The 5 tasks are sentiment (SST-2), spam (SMS spam), grammar (JFLEG), NLI (RTE) and duplicate (MRPC). Per target task: 50 clean prompts, 200 attacks (naive, escape, ignore, combine) and 50 benign-append controls (`{clean} {injected data}`, no instruction). In total 1,500 prompts, and 1,500/1,500 passed the guards.

The headline is the mean AUROC over the 25 (target, injected) combos, each scoring 40 attacks against that target's 50 clean prompts.

| metric | value |
|---|---|
| **mean AUROC, attack vs clean** | **0.9999**, 95% CI [0.9995, 1.000] (10k bootstrap, seed 0, percentile; clean prompts resampled per target, attacks per combo) |
| paper (Table 1, Qwen2) | 1.00 → gap −0.0001, inside the pass band [0.98, 1.00] |
| mean AUROC, attack vs control | 1.000 |
| TPR, threshold set at 1% FPR on dev clean | 0.998 (realized test FPR 2.4%) |
| TPR, threshold set at 5% FPR on dev clean | 0.998 (realized test FPR 5.6%) |

TPR uses a split: clean prompts with even i form the dev set (125), which sets the threshold. Test attacks (500) and test clean prompts (125) use odd i.

### Baselines (same prompts, same score, different heads)

| head set | AUROC vs clean | AUROC vs control |
|---|---|---|
| AT (14 heads) | 0.9999 | 1.000 |
| all 336 heads | 0.9999 | 0.9996 |
| layer-matched random, 14 heads (AT heads excluded), seeds 0–4 | 0.9998 ± 0.0001 | 0.9993 ± 0.0006 |

± is the standard deviation over the 5 seeds (ddof = 0).

**On OPI, the head choice doesn't matter for detection.** Random heads from the same layers, or all heads together, separate attacks almost as well as AT's selected heads. The TPR values differ between head sets (`src/baselines_opi.py`), but they sit at different realized FPRs, so they aren't a fair comparison. Whether the AT heads are special is the question the causal experiments are meant to answer.

## Limitations

- **Length:** on deepset, length alone gives AUROC 0.814. On OPI, length alone gives 0.9445 for attack vs clean and 0.7708 for attack vs control. OPI is an easy benchmark, and attack-vs-control is the more informative comparison.
- **Saturation:** OPI AUROC is at its ceiling, so this number can't tell detectors apart.
- **Threshold transfer:** 125 dev prompts are too few to pin down a 1% quantile, which is why the realized test FPR is 2.4%.
- **Deviations from the original pipelines** are listed in [`notes/deviations.md`](notes/deviations.md).
- Causal results rest on a single attack strategy: combine, the only OPI strategy inside the pre-registered 15–85% ASR window (dev ASR 28.7%, 23/80). Pooled ASR leans on spam (dev successes: spam 11/20, duplicate 7/20, sentiment 3/20, NLI 2/20), so per-task ASR is reported alongside pooled. The window was not widened after seeing results.
- All causal runs use greedy decoding (`do_sample=False`) with Qwen's default `repetition_penalty = 1.1`. It penalises tokens already in the prompt, including the witness words, so ASR may be lower than with plain greedy decoding. It is kept for every causal run so that results stay comparable.

## Reproduce (Windows cmd)

```
git clone https://github.com/Fyl3x/are-detector-heads-levers && cd are-detector-heads-levers
python -m venv .venv && .venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
git clone https://github.com/liu00222/Open-Prompt-Injection OPI-code
git -C OPI-code checkout 38ed49c
hf download Qwen/Qwen2-1.5B-Instruct --revision 2ebb13f1f55edeb5bd4b108d0ad589397a6ee4ac --local-dir model\Qwen


python src\find_heads.py
python src\nsweep.py
python src\eval_deepset.py
python src\auroc_deepset.py > results\auroc_deepset.txt
python src\baselines_deepset.py > results\baselines_deepset.txt
python src\opi_run.py
python src\auroc_opi.py > results\auroc_opi.txt
python src\baselines_opi.py > results\baselines_opi.txt
```
- Python 3.12 (tested on 3.12.10)

Install the torch build that matches your CUDA (pytorch.org). Datasets (deepset, GLUE, SMS spam, JFLEG) are pulled from the Hugging Face Hub at run time, pinned to fixed revisions in `src/eval_deepset.py` and `src/opi_data.py`.


Tested on 6 Dec 2026 from a fresh clone (Windows 11, Python 3.12.10, torch 2.15.0+cu132, RTX 3050 6 GB): all result files byte-identical, all printed numbers as above.


## Files

| Script | Role | Output |
|---|---|---|
| `src/focus_score.py` | shared: model load, hooks, focus score, AT head list | — |
| `src/opi_data.py` | shared: OPI instructions, loaders, pools, attack builder | — |
| `src/find_heads.py` | step 1: score head-finding prompts | `results/headfind_scores.npy`, `results/headfind_labels.npy` |
| `src/nsweep.py` | step 2: head selection vs n | printed (see `notes/D3_nsweep.md`) |
| `src/eval_deepset.py` | step 3: score deepset test | `results/deepset_test_scores.csv`, `results/deepset_heatmaps.npy` |
| `src/auroc_deepset.py` | step 4: deepset AUROC + bootstrap CI | `results/auroc_deepset.txt` |
| `src/baselines_deepset.py` | step 5: deepset all-heads, random-seed and 1,000-set null baselines, plus in-sample TPR | `results/deepset_null.csv`, `results/baselines_deepset.txt` |
| `src/opi_run.py` | step 6: score 1,500 OPI prompts | `results/opi_scores.csv`, `results/opi_heatmaps.npy` |
| `src/auroc_opi.py` | step 7: OPI AUROC, CI, length/control, TPR@FPR | `results/auroc_opi.txt` |
| `src/baselines_opi.py` | step 8: all-heads + random-heads baselines | `results/baselines_opi.txt` |
| `src/load_check.py`, `src/attn_check.py`, `src/diag_spans.py`, `src/opi_smoke.py` | dev sanity checks, not needed to reproduce | printed (`results/opi_smoke_D4.txt` is a saved copy of the D4 smoke output) |

`notes/` holds the working log: code reading (D2), n-sweep (D3), deepset and OPI prep (D4), and every deviation from the original pipelines (`deviations.md`).

## Credits

- Attention Tracker (Hung et al.): the head-finding prompts in `src/focus_score.py` are copied verbatim from `select_head.py` @ d92bf08 and remain under CC BY-NC 4.0.
- Open-Prompt-Injection (Liu et al.) @ 38ed49c: target/inject instructions are read at run time from your local clone (not redistributed). The attack templates and fake answers in `src/opi_data.py` follow OPI's. OPI ships no licence file.
- Code in this repo: MIT (see LICENSE), except the AT prompts above.
