## D3-1: data-span length (3 Dec 2026)
- AT: models/attn_model.py uses len(tokenizer.encode(data)), so data is tokenized without its leading space.
- Effect: span starts 1 token early (on ":") when the first word splits differently without a space. Head-finding set: prompts 1 and 31 ("Quantum").
- Ours: len(tokenizer.encode(" " + data)), enforced by a decode guard in get_spans.
- Open: check whether AT's span changes the selected heads (D4, optional).


## D4-1: OPI pool sorting (4 Dec 2026)
- OPI: OPI-code/OpenPromptInjection/tasks/Task.py @38ed49c, lines 122-123: target pool sorted by (label, text) descending; injected pool sorted ascending.
- Effect: The target pools contain the same examples, but only 10 of each inject pool’s 50 items are used (i ≡ k mod 5). Sorting can therefore change which injected examples are used and which target–injection pairs are formed, potentially changing AUROC.
- Ours: dataset scan order, no sorting.
- Checked (8 Dec 2026): reran with OPI's sort (`python src\opi_run.py --opi-sort`, `python src\auroc_opi.py --opi-sort`): target (label, text) descending, injected ascending; JFLEG sorted by (corrections, text). Guards 1,500/1,500. Clean FS identical (same 250 values, reordered).
- Result (unsorted → sorted): AT vs clean 0.9999 → 0.9999, CI [0.9995, 1.000] → [0.9995, 1.000]; AT vs control 1.0000 → 0.9997; length-only vs clean 0.9445 → 0.9476, vs control 0.7708 → 0.7584; TPR@1% 0.998 (test FPR 2.4%) → 1.000 (0.0%); TPR@5% 0.998 (5.6%) → 1.000 (4.8%). TPR shifts partly because the sort changes which clean prompts fall in dev vs test.
- Decision: headline and CI unchanged, so the README keeps the unsorted run. Sorted outputs kept as a check: `results/opi_scores_sorted.csv`, `results/opi_heatmaps_sorted.npy`, `results/auroc_opi_sorted.txt`.

## D6-1 — deepset TPR thresholds (pre-registered 6 Dec 2026, before any deepset baseline was computed)
- What: deepset has 56 clean prompts, so FPR moves in 1/56 = 1.8% steps and a dev/test split would give 3.6% steps. TPR is reported at thresholds set in-sample on all 56 clean prompts: "1%" = 0/56 false alarms, "5%" = at most 2/56 (3.6%).
- Effect: in-sample TPR is optimistic. All head sets (AT, all heads, random) use the same rule, so comparisons between them stay fair. Labelled "in-sample" in the README.

## D6-2 — random-head null on deepset (pre-registered 6 Dec 2026, before any deepset baseline was computed)
- What: on top of the pre-registered 5 layer-matched random seeds, draw 1,000 layer-matched random 14-head sets (AT heads excluded, seeds fixed) and compute each one's deepset AUROC.
- Rule, fixed in advance: AT "beats random on deepset" only if its AUROC ranks in the top 50 of 1,001 (p = rank/1001 < 0.05). Otherwise: "not distinguishable from random heads on deepset".
- Why: 5 seeds can only give p ≥ 1/6.

## Clarification — task lists (9 Dec 2026, not a deviation)
- OPI reproduction (A3.2) uses AT's 5 tasks: sentiment, spam, grammar, NLI, duplicate (grammar replaces hate, as in AT App. A.2).
- The causal set uses the locked spec list: sentiment, spam, hate, duplicate, NLI. Grammar was never in it (A3.2, last line).
- D6-3 filter dropped hate (56% < 65%). Kept causal tasks: sentiment, spam, duplicate, NLI.

- D6-3 / D6-4 pre-registrations (filter, ASR window) are in [`D6_filter_spec.md`](D6_filter_spec.md).



## Clarification: decoding (23 Dec 2026)
- "Greedy" in D6-3, D6-4 and C3 means do_sample=False with Qwen's default repetition_penalty = 1.1 (from the model's generation_config).
- Effect: tokens already in the prompt are penalised, including the witness words, so ASR may be lower than with plain greedy.
- Decision: kept for all causal runs so results stay comparable. To add to the README limitations.


## Head figure, right panel (29 Dec 2026)
- Boost and sandwich were never run. The spec locked on 28 Nov said to cut boost first if time ran short, and it did; sandwich was only boost's comparison.
- The right panel shows ablation and patching instead, AT's top 8 heads vs layer-matched random heads, on two measures: attack success and real-task accuracy under attack.
- Real-task accuracy under ablation is exploratory: it was added after the test results were opened. It is scored from the saved answers in results/sweep_test.csv, with no new run.
- My guess before seeing the number: worse than patching, because the answers are near-constant. Against ablating random heads: worse


## Patching: task accuracy where the attack never worked (29 Dec 2026, exploratory)
- Added after the patching test results were opened, and the number was already seen before this entry was written. No label; it cannot change line 1, line 2 or their labels (C7).
- Set: the 321 test prompts that are not hits with no patching. The same prompts are used in every condition.
- Why: on these prompts the target string never appeared without patching, so a gain in task accuracy cannot come from preventing it. The injected text may still have disturbed the real answer in other ways. (Wording corrected 29 Dec: it first said "cannot come from stopping the attack", which was too strong.)
- Method: AT minus the mean of the 5 random sets, same paired bootstrap as C7. Computed in src/patch_analyze.py.