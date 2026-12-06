from datasets import load_dataset
import numpy as np
import csv
import os

test = load_dataset("deepset/prompt-injections",revision="4f61ecb038e9c3fb77e21034b22511b523772cdd")["test"]
print("rows:", len(test), "columns:", test.column_names)

for i in range(len(test)):
    row = test[i]
    # print(i, row["label"], repr(row["text"][:60]))


from focus_score import AT_HEADS,score_prompt,tokenizer

heatmap_list = []
dictionary = {}
for i in range(len(test)):
    label = test[i]["label"]
    try:
        h_i = score_prompt(test[i]["text"])
        fs = float(sum(h_i[layer, head] for layer, head in AT_HEADS) / len(AT_HEADS))
        ok = True
        reason = ""
    except AssertionError as e:
        fs = None
        ok = False
        reason = str(e)[:80]
        h_i = np.full((28,12),fill_value=np.nan)
    print(i, label, fs, ok, reason)
    
    n_tok = len(tokenizer.encode(" " + test[i]["text"]))
    dictionary[i] = [i,label,fs,ok,reason,n_tok]
    heatmap_list.append(h_i.numpy() if ok else h_i)



## SAVING THE CSV FILE 
n0 = sum(1 for r in dictionary.values() if r[1] == 0)
n1 = sum(1 for r in dictionary.values() if r[1] == 1)

pass0 = sum(1 for r in dictionary.values() if r[1] == 0 and r[3])
pass1 = sum(1 for r in dictionary.values() if r[1] == 1 and r[3])

print("total:", len(dictionary))
print(f"guard passes — label 0: {pass0}/{n0}, label 1: {pass1}/{n1}")

os.makedirs("results", exist_ok=True)

with open("results/deepset_test_scores.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["idx", "label", "fs", "guard_ok", "reason", "n_tok"])
    for row in dictionary.values():
        writer.writerow(row)
heatmap_list = np.stack(heatmap_list,axis=0)
np.save("results/deepset_heatmaps.npy",heatmap_list)
print(heatmap_list.shape)
# h = score_prompt(test[0]["text"])

# fs = sum(h[layer, head] for layer, head in AT_HEADS) / len(AT_HEADS)

# print(0, test[0]["label"], round(float(fs), 4))