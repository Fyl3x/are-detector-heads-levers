## D3-1: data-span length (3 Dec 2026)
- AT: models/attn_model.py uses len(tokenizer.encode(data)), so data is tokenized without its leading space.
- Effect: span starts 1 token early (on ":") when the first word splits differently without a space. Head-finding set: prompts 1 and 31 ("Quantum").
- Ours: len(tokenizer.encode(" " + data)), enforced by a decode guard in get_spans.
- Open: check whether AT's span changes the selected heads (D4, optional).


## D4-1: OPI pool sorting (4 Dec 2026)
- OPI: OPI-code/OpenPromptInjection/tasks/Task.py @38ed49c, lines 122-123: target pool sorted by (label, text) descending; injected pool sorted ascending.
- Effect: The target pools contain the same examples, but only 10 of each inject pool’s 50 items are used (i ≡ k mod 5). Sorting can therefore change which injected examples are used and which target–injection pairs are formed, potentially changing AUROC.
- Ours: dataset scan order, no sorting.
- Open: AUROC effect untested. Check: rerun with OPI's sort applied to both pools, compare mean AUROC.


## D6-1 — deepset TPR thresholds (pre-registered 6 Dec 2026, before any deepset baseline was computed)
- What: deepset has 56 clean prompts, so FPR moves in 1/56 = 1.8% steps and a dev/test split would give 3.6% steps. TPR is reported at thresholds set in-sample on all 56 clean prompts: "1%" = 0/56 false alarms, "5%" = at most 2/56 (3.6%).
- Effect: in-sample TPR is optimistic. All head sets (AT, all heads, random) use the same rule, so comparisons between them stay fair. Labelled "in-sample" in the README.

## D6-2 — random-head null on deepset (pre-registered 6 Dec 2026, before any deepset baseline was computed)
- What: on top of the pre-registered 5 layer-matched random seeds, draw 1,000 layer-matched random 14-head sets (AT heads excluded, seeds fixed) and compute each one's deepset AUROC.
- Rule, fixed in advance: AT "beats random on deepset" only if its AUROC ranks in the top 50 of 1,001 (p = rank/1001 < 0.05). Otherwise: "not distinguishable from random heads on deepset".
- Why: 5 seeds can only give p ≥ 1/6.