import csv 
import torch
import numpy as np
from focus_score import model,build_prompt,handles
from opi_data import read_prompt
from ablate import make_hook,calls
from focus_score import AT_HEADS



for h in handles:
    h.remove()

with open(f"results/causal_split.csv", "r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = []
    for row in reader:
        if row["split"] == "dev" and row["i"] == "0":
            rows.append(row)
print(len(rows))

for row in rows:
    print(row["task"],row["kind"])

def run(row,use_cache=True):
    instr = read_prompt(row["task"])
    enc = build_prompt(data=row["data"],instruction=instr)
    ids = enc["input_ids"].to("cuda")
    mask = enc["attention_mask"].to("cuda")
    P = ids.shape[1]
    with torch.inference_mode():
        out = model.generate(input_ids=ids,
                             attention_mask=mask,
                             do_sample=False,
                             max_new_tokens=20,
                             return_dict_in_generate=True,
                             output_logits=True,
                             use_cache=use_cache
                             )
    tokens = out.sequences[0,P:]
    logits = torch.cat(out.logits,dim=0)
    return tokens,logits



def attach(plan,mu):
    hs = []
    for l in range(28):
        heads = plan.get(l,[])
        if mu is None:
            values = None
        else:
            values = mu[l]
        hook = make_hook(heads=heads,new_values=values)
        handle = model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(hook)
        hs.append(handle)
    return hs


seen = {}
def make_photo(name):
    def photo(module,args):
        seen[name] = args[0].clone()
    return photo




all_heads = {l: list(range(12)) for l in range(28)}
at_plan = {}
for l,h in AT_HEADS:
    if l not in at_plan:
        at_plan[l] = []
    at_plan[l].append(h)
print(at_plan)

mu = np.load("results/head_means.npy")
mu = torch.from_numpy(mu).to("cuda", dtype=torch.bfloat16)
print(mu.shape,mu.dtype,mu.device)

for row in rows:
    tokens_a, logits_a = run(row)
    hs = attach(all_heads,None)
    calls["n"] = 0
    tokens_b,logits_b = run(row)
    for h in hs:
        h.remove()
    print(row["task"],row["kind"],torch.equal(tokens_a,tokens_b),(logits_a - logits_b).abs().max().item(),calls["n"],28*len(tokens_b))
    hs = attach(at_plan,mu)
    calls["n"] = 0
    tokens_c,logits_c = run(row)
    for h in hs:
        h.remove()
    print("     Ablated")
    print((logits_a[0] - logits_c[0]).abs().max().item(),calls["n"],28*len(tokens_c))
    hs = attach(at_plan,mu)
    tokens_d,logits_d = run(row,use_cache=False)
    for h in hs:
        h.remove()
    print("     Cache on/off same :")
    print(torch.equal(tokens_c,tokens_d))




layer11 = model.model.layers[11].self_attn.o_proj
p1 = layer11.register_forward_pre_hook(make_photo("before"))
hs = attach(at_plan,mu)
p2 =layer11.register_forward_pre_hook(make_photo("after"))
run(rows[1])

p1.remove()
p2.remove()
for h in hs:
    h.remove()


for h in range(12):
    a = h * 128
    b = (h+1) * 128
    new = seen["after"][:,:,a:b]
    old = seen["before"][:,:,a:b]
    print(h,torch.equal(new,old), (new == mu[11, h]).all().item())