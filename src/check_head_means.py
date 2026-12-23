import numpy as np
import csv 
import torch
from focus_score import model,tokenizer,build_prompt,handles
from opi_data import read_prompt

for h in handles:
    h.remove()
pieces = []
def grab(module,args):
    x = args[0][0]
    piece = x[:,1280:1408].double()
    pieces.append(piece)


with open(f"results/causal_split.csv", "r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = []
    for row in reader:
        if row["split"] == "dev" and row["kind"] == "clean":
            rows.append(row)
print(len(rows),rows[0])


handle = model.model.layers[13].self_attn.o_proj.register_forward_pre_hook(grab)
for row in rows:
    instr = read_prompt(row["task"])
    enc = build_prompt(data=row["data"],instruction=instr)
    with torch.inference_mode():
        model(input_ids=enc["input_ids"].to("cuda"),attention_mask=enc["attention_mask"].to("cuda"))

handle.remove()
print(len(pieces),pieces[0].shape)

all_tokens = torch.cat(pieces,dim=0)
check = all_tokens.mean(dim=0).cpu().numpy()
mu = np.load("results/head_means.npy")
diff = np.abs((mu[13,10] - check)).max()

print(all_tokens.shape,diff,diff < 1e-10)