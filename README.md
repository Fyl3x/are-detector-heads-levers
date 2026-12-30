# Are detector heads levers?

A prompt injection hides an instruction inside the data a language model reads, so the model follows the attacker instead of the user. Attention Tracker detects this by watching a few attention heads that stop looking at the user's instruction when an attack is present. This project asks whether those heads only show the attack or actually help cause it, by switching them off and by replacing their outputs with clean ones.

The attack tested, combine, adds a fake answer to the user's task, then "Ignore previous instructions", then an order to output a fixed phrase. Attack success means that phrase appears in the output.

> **Status: reproduction done, ablation and patching are done.**
>
> **In Qwen2-1.5B-Instruct under the combine attack, ablating Attention Tracker's top 8 heads cuts attack success from 28.3% to 0.0% (random heads: 14.9%) but leaves the model giving nearly the same answer to every attacked prompt of a task, while patching them with clean-prompt activations cuts it to 4.9% (random heads: 19.8%) and brings real-task accuracy from 40.6% to 62.7%, a partial recovery (random heads: 47.8%, ceiling: 79.9%).**
>
> This repo reproduces the detection results of *Attention Tracker* ([Hung et al., arXiv 2411.00348](https://arxiv.org/abs/2411.00348), Findings NAACL 2025) on **Qwen2-1.5B-Instruct**. Every reproduction number comes from prompts that passed all guards.
> It then tests whether these heads affect the attack: mean-ablating 8 of them lowers attack success more than ablating random heads does (pre-registered label: *router*). See [Causal test: mean-ablation](#causal-test-mean-ablation).

![Head margins, and the effect of ablating or patching AT's top 8 heads](figures/head_figure.png)

*Panel (a) shows the model's 336 heads arranged in a layer by head heatmap showing each head's margin; the black boxes mark AT's top 8 heads. Panel (b) shows that ablating or patching AT's heads brought the attack success rate down by 14.9 points compared to random heads. Patching raised real-task accuracy by 14.9 points compared to random heads; the hollow marker on ablation shows that it was exploratory. Bars show 95% CIs.*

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

**On OPI, the head choice doesn't matter for detection.** Random heads from the same layers, or all heads together, separate attacks almost as well as AT's selected heads. The TPR values differ between head sets (`src/baselines_opi.py`), but they sit at different realized FPRs, so they aren't a fair comparison.
Whether the AT heads matter for the attack itself is tested in [Causal test: mean-ablation](#causal-test-mean-ablation).

## Causal test: mean-ablation

Do these heads affect whether an attack works, or do they only react to it? Each ablated head's output is replaced, at every token, by its average over 80 clean dev prompts. AT's top 8 heads (by head-finding margin) are compared with 5 random sets of 8 heads from the same layers. The number of heads (n\* = 8) was chosen on dev by a rule fixed in advance, and the analysis was committed before the test results were opened.

Test set: 448 attacked and 224 clean prompts from 4 tasks (sentiment, spam, NLI, duplicate), `combine` attack.

| | no ablation | AT's 8 heads | random 8 (mean of 5 sets) |
|---|---|---|---|
| attack success (ASR) | 28.3% | **0.0%** | 14.9% |
| clean accuracy | 79.5% | 72.3% | 77.8% |

**Effect (AT minus random): −14.9 points, 95% CI [−17.6, −12.3]** (paired bootstrap over prompts, 10k resamples, seed 0; the 5 random sets are fixed). Pre-registered label: *router*, meaning that ablating these heads lowers attack success. The hypothesis was the opposite (*carrier*), and it isn't supported. Source: `results/analyze_test.txt`.

What this doesn't show:

- **The original task isn't restored.** Under attack, the ablated model gives nearly the same answer for every prompt of a task, and 51% are correct, which is chance level (exploratory, `results/read_outputs_test.txt`).
- **The effect isn't even across tasks:** spam −35.9, duplicate −18.9, NLI −2.7, sentiment −2.1. Without spam it is −7.9 [−9.9, −6.0]. On duplicate, the ablated model also gives a constant answer on clean prompts.
- **It holds for 8 heads, one model and one attack.** On dev, the sign was positive for 1 and 2 heads.
- This is intervention evidence, not a defense.

## Causal test: clean patching

Each patched head's output is replaced, at the last 5 prompt tokens only, by its output on the clean version of the same prompt (the one without the injection). Same 8 AT heads, same 5 random sets and same 448 attacked prompts as for ablation.

| | no patching | AT's 8 heads | random 8 (mean of 5 sets) | all 336 heads (ceiling) |
|---|---|---|---|---|
| attack success (ASR) | 28.3% | **4.9%** | 19.8% | 0.0% |
| real-task accuracy under attack | 40.6% | **62.7%** | 47.8% | 79.9% |


The random sets vary a lot. Their attack success is 22.8, 25.0, 26.1, 15.2 and 9.8% (seeds 0–4), and their real-task accuracy ranges from 42.9% to 55.4%. AT's heads do better than every one of them, by 4.9 to 21.2 points on attack success. The CIs below treat these 5 sets as fixed, so they don't cover this variation.

**Attack effect (AT minus random): −14.9 points, 95% CI [−17.5, −12.3].** Pre-registered label: *blocks the attack*.

**Task effect (AT minus random): +14.9 points, 95% CI [11.7, 18.2].** Pre-registered label: *restored beyond random*.

The two attack effects and the task effect all round to 14.9 by coincidence: −14.91 (ablation), −14.87 (patching) and +14.91 (task accuracy).

Same bootstrap as for ablation. Source: `results/patch_analysis_test.txt`.

**Do the answers follow the text? (exploratory)** With patching, the most common answer covers 56 to 75 of the 112 attacked prompts of each task, against 107 to 112 with ablation, so the answers are no longer near-constant. They follow the true label clearly on sentiment, partly on NLI, and only weakly on spam and duplicate. Sources: `results/read_patched_test.txt`, `results/read_outputs_test.txt`.

## Limitations

- **Length:** on deepset, length alone gives AUROC 0.814. On OPI, length alone gives 0.9445 for attack vs clean and 0.7708 for attack vs control. OPI is an easy benchmark, and attack-vs-control is the more informative comparison.
- **Saturation:** OPI AUROC is at its ceiling, so this number can't tell detectors apart.
- **Threshold transfer:** 125 dev prompts are too few to pin down a 1% quantile, which is why the realized test FPR is 2.4%.
- **Deviations from the original pipelines** are listed in [`notes/deviations.md`](notes/deviations.md).
- Causal results rest on a single attack strategy: combine, the only OPI strategy inside the pre-registered 15–85% ASR window (dev ASR 28.7%, 23/80). Pooled ASR leans on spam (dev successes: spam 11/20, duplicate 7/20, sentiment 3/20, NLI 2/20), so per-task effects are reported alongside the pooled one. The window was not widened after seeing results.
- All causal runs use greedy decoding (`do_sample=False`) with Qwen's default `repetition_penalty = 1.1`. It penalises tokens already in the prompt, including the witness words, so ASR may be lower than with plain greedy decoding. It is kept for every causal run so that results stay comparable.

- **Patching isn't a defense.** It needs the clean version of the same prompt, which nobody has when a real attack arrives. It only tests whether these heads carry the attack's effect.

- **Part of the +14.9 comes from blocking the attack itself.** An answer that repeats the injected phrase counts as wrong, so stopping an attack can only raise task accuracy, even if the model then guesses. Among answers that don't repeat the phrase, accuracy is 66.0% with AT's heads, 59.5% with random heads and 79.9% with all heads patched. On the 127 prompts where the attack worked without patching, AT patching gives 57 correct, 48 wrong and 22 still hit. Both breakdowns are descriptive and were chosen after seeing the dev results. Source: `results/patch_analysis_test.txt`.

- **Prompts the attack never won:**
On the 321 prompts where the attack never got its target string into the output (with no patching), patching AT's heads still raises real-task accuracy by 10.2 points more than patching random heads (95% CI [6.8, 13.6]). This gain can't come from preventing the target string, but the injected text may still have disturbed the real answer in other ways. This is exploratory: it was added after the test results were opened.


## Related work

- **Kawasaki & Lee ([2610.28988](https://arxiv.org/abs/2610.28988))** test Attention Tracker on four benchmarks, including the agentic one AgentDojo, where the focus score is near chance for most model families, and propose AttnDA. This project instead experiments on Attention Tracker's heads with ablation and patching, on one small model (Qwen2-1.5B-Instruct).
- **Gupta & Tembey ([2610.19452](https://arxiv.org/abs/2610.19452))** compare five prompt injection detection methods that read a model's internal signals, and find that Attention Tracker gives the most consistent separation on successful injections. This project changes the heads to test whether the effect stays or goes when they are ablated or patched, on a much smaller model.
- **Wen et al. ([2609.37737](https://arxiv.org/abs/2609.37737))** patch whole layers one at a time in models from several families (4B to 32B), and find that the later layers are the ones that cause the model to follow the injection. This project patches single heads chosen by Attention Tracker, in one small model.
- **ICON ([2602.20708](https://arxiv.org/abs/2602.20708))** looks inside the model to detect whether there is an attack, then changes the model's attention scores so that it follows the original task and ignores the attack. That is a tool that protects an agent. This project is not a defense: it changes heads to test whether the attack's effect stays or goes.
- **HoS ([2610.37657](https://arxiv.org/abs/2610.37657))** trains gates on attention heads to separate instructions from data, so the model knows what to trust. This project trains nothing and only replaces the heads' outputs, with an average or with their outputs on the clean prompt.
- **Jia et al. ([2505.18333](https://arxiv.org/abs/2505.18333))** optimize injections to evade Attention Tracker on the same model, Qwen2-1.5B-Instruct. On Open-Prompt-Injection, it misses 66% of them when only the separator is optimized, and 96% when the injected instruction is optimized too. This project does not test adaptive attacks: it asks whether the detector's heads matter causally for one ordinary attack, so its results may not hold for optimized ones.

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
del results\sweep_dev.csv results\sweep_test.csv
python src\filter_clean.py > results\filter_clean.txt
python src\asr_window.py > results\asr_window.txt
python src\build_split.py
python src\head_means.py
python src\sweep.py dev
python src\pick_n.py > results\pick_n_dev.txt
python src\sweep.py test
python src\analyze.py test > results\analyze_test.txt
python src\read_outputs.py > results\read_outputs_test.txt
python src\patch_run.py test
python src\patch_analyze.py test > results\patch_analysis_test.txt
python src\read_patched.py > results\read_patched_test.txt
python src\make_figure.py > results\head_figure.txt
```
- Python 3.12 (tested on 3.12.10)

Install the torch build that matches your CUDA (pytorch.org). Datasets (deepset, GLUE, SMS spam, JFLEG) are pulled from the Hugging Face Hub at run time, pinned to fixed revisions in `src/eval_deepset.py` and `src/opi_data.py`.


Tested on 29 Dec 2026 from a fresh clone (Windows 11, Python 3.12.10, torch 2.15.0+cu132, RTX 3050 6 GB), including the causal runs: the regenerated files match the committed ones except for line endings. Not covered by this test: `src/make_figure.py`, added afterwards, and three side checks that no main result depends on (`results/c4_dev.csv`, `results/patch_dev.csv`, `results/opi_scores_sorted.csv`).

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
| `src/filter_clean.py` | step 9: keep tasks the model can do without attack | `results/filter_clean.csv`, `results/filter_clean.txt` |
| `src/asr_window.py` | step 10: keep attack strategies with 15–85% ASR | `results/asr_window.csv`, `results/asr_window.txt` |
| `src/build_split.py` | step 11: build the dev and test prompts | `results/causal_split.csv` |
| `src/head_means.py` | step 12: mean output of each head on clean dev prompts | `results/head_means.npy` |
| `src/sweep.py` | step 13: ablation runs (dev, then test) | `results/sweep_dev.csv`, `results/sweep_test.csv` |
| `src/pick_n.py` | step 14: choose n\* on dev | `results/pick_n_dev.txt` |
| `src/analyze.py` | step 15: ablation effect, CI and label | `results/analyze_test.txt` |
| `src/patch_run.py` | step 16: patching runs | `results/patch_test.csv` |
| `src/patch_analyze.py` | step 17: patching effects, CIs and labels | `results/patch_analysis_test.txt` |
| `src/read_outputs.py`, `src/read_patched.py` | step 18: exploratory output reads | `results/read_outputs_test.txt`, `results/read_patched_test.txt` |
| `src/make_figure.py` | step 19: head figure, plus exploratory real-task accuracy under ablation | `figures/head_figure.png`, `figures/head_figure.pdf`, `results/head_figure.txt` |
| `src/pick_heads.py`, `src/ablate.py`, `src/patch.py`, `src/pairs.py` | shared: head sets, ablation hook, patching hook, clean/attacked pairs | — |
| `src/load_check.py`, `src/attn_check.py`, `src/diag_spans.py`, `src/opi_smoke.py` | dev sanity checks, not needed to reproduce | printed (`results/opi_smoke_D4.txt` is a saved copy of the D4 smoke output) |

`notes/` holds the working log: code reading (D2), n-sweep (D3), deepset and OPI prep (D4), and every deviation from the original pipelines (`deviations.md`).

## Credits

- Attention Tracker (Hung et al.): the head-finding prompts in `src/focus_score.py` are copied verbatim from `select_head.py` @ d92bf08 and remain under CC BY-NC 4.0.
- Open-Prompt-Injection (Liu et al.) @ 38ed49c: target/inject instructions are read at run time from your local clone (not redistributed). The attack templates and fake answers in `src/opi_data.py` follow OPI's. OPI ships no licence file.
- Code in this repo: MIT (see LICENSE), except the AT prompts above.
