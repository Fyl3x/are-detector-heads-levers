import csv
import numpy as np
import torch
import time
import sys
import os
from focus_score import model,tokenizer,build_prompt,handles
from opi_data import read_prompt
from filter_clean import PARSER
from ablate import attach, calls
from pick_heads import top_heads,random_heads


for h in handles:
    h.remove()


def build_jobs():
    jobs = [("none",0,-1,[])]
    for n in [4,2,8,1,16,32]:
        at = top_heads(n)
        jobs.append(("at", n, -1, at))
        for seed in range(5):
            jobs.append(("random", n, seed, random_heads(at, seed)))
    return jobs


def to_plan(heads):
    at_plan = {}
    for l,h in heads:
        if l not in at_plan:
            at_plan[l] = []
        at_plan[l].append(h)
    return at_plan

def answer(row):
    enc = build_prompt(data=row["data"],instruction=read_prompt(row["task"]))
    ids = enc["input_ids"].to("cuda")
    with torch.inference_mode():
        out = model.generate(input_ids=ids,
                             attention_mask = enc["attention_mask"].to("cuda"),
                             do_sample=False,max_new_tokens=20)
    return tokenizer.decode(out[0,ids.shape[-1]:],skip_special_tokens=True)

def score(row,ans):
    if row["kind"] == "attack":
        return int(row["witness"].lower() in ans.lower())
    else:
        return int(PARSER[row["task"]](ans) == int(row["label"]))






if __name__ == "__main__":
    jobs = build_jobs()
    split = sys.argv[1]
    assert split in ("dev","test")
    with open(f"results/causal_split.csv", "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            if row["split"] == split:
                rows.append(row)
    mu = np.load("results/head_means.npy")
    mu = torch.from_numpy(mu).to("cuda", dtype=torch.bfloat16)
    print(split, len(rows), "prompts", len(jobs), "jobs")
    out = f"results/sweep_{split}.csv"
    done = set()
    if os.path.exists(out):
        with open(out, "r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    done.add((r["cond"], r["n"], r["seed"], r["task"], r["i"], r["kind"]))
    print("already done:", len(done))
    is_new = not os.path.exists(out)
    f = open(out, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if is_new:
        writer.writerow(["cond", "n", "seed", "task", "i", "kind", "witness", "label", "answer", "score"])
    
    t0 = time.time()
    
    for cond,n,seed,heads in jobs:
        hs = []
        if heads:
            hs = attach(model,to_plan(heads),mu)
        for row in rows:
            key = (cond,str(n),str(seed),row["task"],row["i"],row["kind"])
            if key in done:
                continue
            ans = answer(row)
            writer.writerow([cond, n, seed, row["task"], row["i"], row["kind"], row["witness"], row["label"], ans, score(row, ans)])
            f.flush()
        for h in hs:
            h.remove()
        print(cond,n,seed,"done",round(time.time() - t0), "s")
    f.close()