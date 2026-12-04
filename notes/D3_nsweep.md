## D3: Head selection sweep

**Setup:** I used Qwen2-1.5B-Instruct with bf16 and eager attention, on 30 clean and 30 attack prompts from AT’s Code.

I selected a head when `(mu_c − mu_a) − n(sd_c + sd_a) > 0`, using `np.std` with `ddof=0` and a strict `> 0` comparison, as AT does.

**D3-1 span note:** AT encodes the data by itself to get its length. On 2 of the 60 prompts starting with “Quantum,” this makes the end-anchored span start one token early, including : in the data span. I use the space-prefixed length and a decode guard.

### Sweep results

| n | Heads selected | Overlap with AT | Mismatches |
|---:|---:|:---:|---|
| 0 | 261 | 14/14 | 247 extras |
| 1 | 116 | 14/14 | 102 extras |
| 2 | 54 | 14/14 | 40 extras |
| 3 | 25 | 14/14 | 11 extras |
| 4 | 14 | 14/14 | None |
| 5 | 6 | 6/14 | 8 AT heads dropped |

### Extra heads at n=3

| Head (layer, head) | Margin |
|:---:|---:|
| (14, 10) | 0.122927 |
| (13, 9) | 0.084831 |
| (10, 3) | 0.067039 |
| (11, 6) | 0.056906 |
| (10, 9) | 0.042959 |
| (10, 11) | 0.036332 |
| (11, 7) | 0.017488 |
| (15, 10) | 0.016376 |
| (14, 6) | 0.010803 |
| (15, 0) | 0.006703 |
| (3, 0) | 0.000329 |

The expected `(8, 5)` was not among the n=3 extras. Its n=4 margin is only −0.00402, but it also remains unselected at n=3; its tiny standard-deviation sum makes it a degenerate head, not a true near-miss.

### AT heads dropped at n=5

| Head (layer, head) | Margin |
|:---:|---:|
| (10, 6) | −0.034234 |
| (11, 0) | −0.039540 |
| (11, 2) | −0.035275 |
| (11, 9) | −0.049119 |
| (11, 11) | −0.038556 |
| (13, 10) | −0.091572 |
| (18, 9) | −0.081851 |
| (19, 7) | −0.047841 |

### Robustness

I calculated `n* = (mu_c − mu_a) / (sd_c + sd_a + 1e-8)`. The weakest AT head is **(13, 10)** at **4.26980**; the strongest non-AT head is **(10, 3)** at **3.84998**. This gives an n* window of **[3.85, 4.27]** where the selected set is the 14 AT heads.


The standard deviations use `ddof=0`, matching NumPy’s default and AT’s `np.std`. Head **(3, 0)** has an n=3 margin of **0.000329**, so it is a borderline extra.

With ddof=1, every n* scales by √(29/30) ≈ 0.983 (4.27 → 4.20, 3.85 → 3.78); the selection is unchanged.

**Conclusion:** AT’s 14 Qwen2 heads are reproduced exactly at n=4. Selection is stable for n ∈ (3.85, 4.27). The paired sanity check was 30/30.

AT’s `select_head.py` reports a sweep over n=0..5 rather than naming one official n; n=4 is where my sweep matches all 14 heads. [AT `select_head.py`](https://github.com/khhung-906/Attention-Tracker/blob/d92bf08/select_head.py)