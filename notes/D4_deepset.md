paper_auroc_qwen2_deepset: 0.98  (AT Table 1, Qwen2 row, AT column; 2 decimals)
paper_auroc_qwen2_opi:     1.00  (same table)
pass band deepset: [0.96, 1.00]; stop if < 0.90
n_test: 116 (56 clean / 60 attack), guards 116/116


result: AUROC 0.976, 95% CI [0.948, 0.996], 10k bootstrap, seed 0, valid 10000
length-only AUROC: 0.814 (confound note for README limitations)
reproduce: python src\eval_deepset.py && python src\auroc_deepset.py
deferred to D5: TPR@1%/5% FPR, all-heads + random-heads baselines