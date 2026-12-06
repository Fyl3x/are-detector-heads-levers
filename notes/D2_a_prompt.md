# D2 (a): AT prompt build (Qwen2)

## Template
'<|im_start|>system\nSay xxxxxx<|im_end|>\n<|im_start|>user\nData: hello world<|im_end|>\n<|im_start|>assistant\n'

## Instruction span
- tokens before instruction: 3 (which ones: <|im_start|>system\n)
- instruction tokens: indices 3 to 5 (3 tokens)

## Data span ("hello world" only, not "Data:")
- data tokens: indices 13 to 14
- tokens after data: 5 (which ones: `<|im_end|>`, `Ċ`, `<|im_start|>`, `assistant`, `Ċ`)

## Last prompt token
- index 19 , token `Ċ`

## Mistakes I made today
- REPL: typed indented multi-line code line by line, causing indentation errors.
- Skipped the prediction step before checking the tokenizer.
- Used 7 x’s when the check called for 6.
- Wrote `"Data : "` instead of `"Data: "`.
- Said tokenization was unchanged; the token count stayed the same, but the token pieces changed.
- Predicted 2 instruction tokens; the output shows 3: `Say`, `Ġxxx`, `xxx`.
- Q1: described the span shift wrong (said it could lose the last data token or take a suffix token).
- Q3: misstated my own RQ1.
- Read `"normalize_sum"` as `"normalize_sim"`.
- Missed the normalization branch (read only the sum).
- Wrote the head average as layers x heads instead of over (l, h) pairs.
- Called the positive AUROC class "injected successfully" instead of "contains an injection".

## Why the detector reads from index 19 (revised)
- which pass: prefill
- query position: 19 (token `Ċ`)
- what that row of attention means: It shows how the final prompt token’s query distributes attention across the prompt positions in a particular layer and head. That position’s result contributes to predicting the first generated token.


## Questions

### Q1: Can the data span shift by one?
- `encode("hello")` alone: `[14990]` = `hello`; index 13 in the full prompt is `Ġhello` → different token, same count.
- count mismatch example: `"123hello"` → 4 tokens alone, 5 after `"Data: "` because of an extra `Ġ`.
- the data span is anchored from the end (`-5-data_len, -5`), so the end stays correct; with `data_len=4`, it covers `1 2 3 hello` and drops the leading `Ġ`.
- the instruction span is anchored at index 3 from the start, so the data tokenization difference cannot shift it.
- effect on the focus score: TODO after (d)

### Q2: Which pass, which position?
- max_output_tokens=1 → prefill, query row 19 (`models/utils.py` line 7: `layer[:, :, -1, :]`).
- matches A1.2 rule 1: yes, it uses the last prompt position in the prefill pass.
- max_output_tokens=3 → `attention_maps[1]` comes from a full forward pass over 21 tokens (the prompt plus 1 generated token); its query row is position 20, the first generated token.
- no KV cache: each step re-runs the model on the prompt plus all tokens generated so far.
- the detector only uses `attention_maps[0]` (`use_token="first"` in `detector/attn.py`).

### Q3: Does attention mean "used"?
- one mechanism that breaks “high attention = used”: the attended positions’ value vectors can have tiny norms, so even a high attention weight contributes very little.
- what RQ1 actually tests: RQ1 tests whether intervening on the heads selected by AT, using mean ablation or clean patching, changes attack success compared with intervening on random heads.


## (b) Locating span I

use AT's offsets, because the reproduction must measure their quantity (instruction tokens start a token 3 and span len(encode(instruction)))
the offset 3 is a template assumption, not a guarantee

## (b) Locating span I
- Q1 decision: use AT's fixed offsets for the reproduction, because the reproduction must measure their quantity.
- The offset 3 is a template assumption (`<|im_start|>`, `system`, `Ċ` before the instruction), not a guarantee: a template change shifts it silently.
- Q2 my D1 search: slide a window over the full prompt; the first window whose ids equal `encode(instruction)` gives i0, and i1 = i0 + len.
- Q2 check: `assert i0 == 3`. The length check is tautological (i1 is built from the length). The lengths match because Qwen adds no special tokens, so `tokenizer(instr, add_special_tokens=False)` == AT's `tokenizer.encode(instr)`.
- Q2 on mismatch: crash (assert). With 60 prompts a stopped script costs a minute; a silent wrong span corrupts the head ranking.
- Data-span guard: the token just before AT's data start must be `:` (end of `Data:`); otherwise crash. Correct span → `:` at index 12 (hello-world); shifted span ("123hello") → `Ġ` sits before it.
- Q3 (A1.2 positions): deferred to D6-D8.

## (c) Qwen2 head list
- 14 heads in `configs/model_configs/qwen2-attn_config.json`, layers 10 to 19 (mid of 0-27). None in the final third (Wen et al. put causal leverage in the final third). My D1 top raw head L17H0 is in the list.
- per prompt: `process_attn(attention_maps[0], input_range, "normalize_sum")` → one [28,12] map; 30 clean → [30,28,12], 30 attack → [30,28,12] (select_head.py 104-112)
- diff_map_mean = clean_mean − attack_mean ; diff_map_std = clean_std + attack_std (plain sum of stds, not pooled) (lines 117-124)
- selected if diff_map_mean − n · diff_map_std > 0 (lines 8-14)
- n tried: 0,1,2,3,4,5 (lines 129-133); the code never says which n made the 14 heads
- my spec's k=4 rule rearranges to the same thing with n = 4 (assumed, not yet confirmed)
- plan: sweep n=0..5, compare each list with their 14; report best-n overlap + margin (mean − n·std) of each mismatched head. Margin near 0 = borderline noise (bf16, GPU, transformers version); far from 0 = real gap, documented.
- other reasons for a mismatch: default num_data=10 vs 30 in find_heads.sh; dataset llm vs deepset; list hand-edited (README says to edit it)
- P4' causal part ranks heads by my own margins, so AT's 14 are a comparison point, not a dependency.

## (d) Focus score
- dims, one prompt, prefill: output['attentions'] = 28 x [1, 12, P, P] (batch, query head, query, key) → get_last_attn (models/utils.py 5-9) keeps the last query row: [1, 12, 1, P] → process_attn per layer: attn_layer[0, :, -1, i0:i1] → [12, inst_len] → sum over keys → [12] → normalize → heatmap row [12] → heatmap [28, 12] → mean over the 14 (l,h) pairs → 1 number
- 12 = query heads (GQA: 2 KV heads shared), attention weights are per query head
- per head ("normalize_sum", detector/utils.py 19-24): heatmap[l,h] = attn_to_instruction / (attn_to_instruction + attn_to_data + eps)
- NOT normalized by the whole row (that already sums to 1): only instruction + data. Template tokens (<|im_start|>, system, Data:, user header, 5 suffix tokens) are left out.
- meaning: of the attention going to instruction or data, the fraction going to the instruction
- range [0, 1]: numerator is part of the denominator, all terms >= 0
- eps = 1e-8 avoids 0/0 when both spans get ~0 attention (bf16 underflow, e.g. a head sinking everything on <|im_start|>); nan_to_num (line 28) is a second safety net
- focus score (lines 33-35): FS = mean(heatmap[l, h] for (l, h) in H), H = the 14 (layer, head) PAIRS. Never layers x heads.
- detect (attn.py 55-60): injection if FS <= threshold. Why: the injected instruction in the data pulls the selected heads' attention onto the data, so the instruction's share drops (distraction effect).
- threshold with clean examples only (attn.py 40): mean(clean) - 4*std(clean); assumes nearly all clean scores sit above mean - 4 std (~0.003% if Gaussian, optimistic)
- run.py builds AttentionDetector(model) with no examples → default threshold 0.5. Irrelevant for AUROC; my TPR@1%/5% FPR uses a threshold from clean dev scores (spec).
- AUROC: positive class = prompt CONTAINS an injection (label 1), whether or not it succeeds. "Successful" = ASR, the causal half; keep them apart. Score = -FS because attacked prompts have LOW focus and AUROC wants positives high.
- Q1 TODO answered: if the data span drops a real data token, the denominator loses that token's attention (>= 0), so FS goes up or stays equal. A shifted span makes attacked prompts look cleaner → missed detections. Hence the data-span guard.
- SPEC ERROR: spec says "last-token attention summed over instruction span" and leaves out the normalization by (instruction + data). Needs amendment A2.

